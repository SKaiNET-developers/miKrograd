package org.mikrograd.export

import org.mikrograd.diff.*
import org.mikrograd.utils.topoOrder

/**
 * StableHLO text exporter for scalar graphs (rank-0 tensors).
 */
object StableHloExporter {
    data class Config(
        val elementType: ElementType = ElementType.f64,
        val paramsAsArgs: Boolean = true,
        val functionName: String = "forward"
    )

    fun export(
        outputs: List<AutoDiffNode>,
        inputs: List<AutoDiffNode> = inferInputs(outputs),
        elementType: ElementType = ElementType.f64,
        paramsAsArgs: Boolean = true,
        functionName: String = "forward"
    ): String = export(
        outputs = outputs.map { it.stableId },
        inputs = inputs.map { it.stableId },
        elementType = elementType,
        paramsAsArgs = paramsAsArgs,
        functionName = functionName
    )

    /**
     * Public API surface per task list.
     */
    fun export(
        outputs: List<Long>,
        inputs: List<Long>,
        elementType: ElementType = ElementType.f64,
        paramsAsArgs: Boolean = true,
        functionName: String = "forward"
    ): String {
        throw IllegalArgumentException("Id-only export requires a nodes universe. Use export(outputsNodes, inputNodes, ...) or export(allNodes, inputsIds, outputsIds, ...)")
    }

    /**
     * Export using a universe of nodes (e.g., all nodes in a graph or reachable set), resolving ids.
     */
    fun export(
        allNodes: Collection<AutoDiffNode>,
        inputs: List<Long>,
        outputs: List<Long>,
        elementType: ElementType = ElementType.f64,
        paramsAsArgs: Boolean = true,
        functionName: String = "forward"
    ): String {
        require(outputs.isNotEmpty()) { "At least one output must be specified" }
        val byIdAll = allNodes.associateBy { it.stableId }
        val outputNodes = outputs.map { oid -> byIdAll[oid] ?: error("Unknown output id=$oid") }
        val order = topoOrder(outputNodes)
        val byId = order.associateBy { it.stableId }

        // Validate that all declared inputs exist in the subgraph
        inputs.forEach { id -> require(byId.containsKey(id)) { "Input id=$id not reachable from outputs" } }

        val typeStr = "tensor<${if (elementType == ElementType.f32) "f32" else "f64"}>"

        val sb = StringBuilder()
        sb.appendLine("module {")

        // Function signature
        val argsSig = inputs.joinToString(", ") { "%arg${inputs.indexOf(it)}: $typeStr" }
        val retsSig = outputs.joinToString(", ") { typeStr }
        sb.appendLine("  func.func @${functionName}(${argsSig}) -> (${retsSig}) {")

        // Map node id -> SSA name
        val ssa = mutableMapOf<Long, String>()
        // Seed arguments mapping (inputs and optionally params)
        inputs.forEachIndexed { idx, id -> ssa[id] = "%arg$idx" }

        // Helper for constants
        fun emitConst(name: String, value: Double) {
            sb.appendLine("    $name = stablehlo.constant dense<$value> : $typeStr")
        }

        // Emit ops in topological order
        for (node in order) {
            val id = node.stableId
            if (ssa.containsKey(id)) continue // already mapped (function arg)

            when (node.role) {
                NodeRole.CONST -> {
                    val name = "%n$id"
                    val v = node.constLiteral ?: node.data
                    emitConst(name, v)
                    ssa[id] = name
                }
                NodeRole.INPUT, NodeRole.PARAM -> {
                    // If not mapped as args, treat as const or separate parameters.
                    if (paramsAsArgs) {
                        // If it's not in the inputs list but role says PARAM/INPUT reachable, add implicit arg
                        if (!inputs.contains(id)) {
                            val idx = ssa.values.count { it.startsWith("%arg") }
                            val argName = "%arg$idx"
                            ssa[id] = argName
                            // Note: we cannot change signature now; recommend providing all inputs explicitly.
                        }
                    } else {
                        // Default policy when not args: encode current data as constant
                        val name = "%n$id"
                        emitConst(name, node.data)
                        ssa[id] = name
                    }
                }
                else -> {
                    // Regular op mapped from opKind
                    val opname = when (node.opKind) {
                        OpKind.ADD -> "stablehlo.add"
                        OpKind.SUB -> "stablehlo.subtract"
                        OpKind.MUL -> "stablehlo.multiply"
                        OpKind.DIV -> "stablehlo.divide"
                        OpKind.NEG -> "stablehlo.negate"
                        OpKind.POW -> "stablehlo.power"
                        OpKind.TANH -> "stablehlo.tanh"
                        OpKind.EXP -> "stablehlo.exponential"
                        OpKind.LOG -> "stablehlo.log"
                        OpKind.RELU -> "stablehlo.maximum"
                        OpKind.INPUT, OpKind.PARAM, OpKind.CONST, OpKind.OUTPUT -> null
                    }

                    val res = "%n$id"
                    val ops = node.children.map { ssa[it.stableId] ?: error("Missing SSA for input id=${it.stableId}") }

                    if (node.opKind == OpKind.RELU) {
                        // x -> maximum(x, 0.0)
                        val zeroName = "%n${id}_zero"
                        emitConst(zeroName, 0.0)
                        sb.appendLine("    $res = stablehlo.maximum ${ops[0]}, $zeroName : $typeStr")
                    } else if (opname != null) {
                        when (node.opKind) {
                            OpKind.NEG -> {
                                sb.appendLine("    $res = $opname ${ops[0]} : $typeStr")
                            }
                            else -> {
                                val operands = ops.joinToString(", ")
                                sb.appendLine("    $res = $opname $operands : $typeStr")
                            }
                        }
                    }

                    ssa[id] = res
                }
            }
        }

        // Return outputs
        val retVals = outputs.joinToString(", ") { oid -> ssa[oid] ?: error("Missing SSA for output $oid") }
        sb.appendLine("    func.return $retVals : (${retsSig})")
        sb.appendLine("  }")
        sb.appendLine("}")
        return sb.toString()
    }

    private fun inferInputs(outputs: List<AutoDiffNode>): List<AutoDiffNode> {
        // Inputs are leaves with role INPUT or PARAM reachable from outputs
        val order = topoOrder(outputs)
        return order.filter { it.children.isEmpty() && (it.role == NodeRole.INPUT || it.role == NodeRole.PARAM) }
    }
}
