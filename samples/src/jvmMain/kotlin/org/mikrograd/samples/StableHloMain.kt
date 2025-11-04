package org.mikrograd.samples

import org.mikrograd.diff.*
import org.mikrograd.export.StableHloExporter

fun buildReluAdd(): AutoDiffNode {
    val a = ForwardPassNode(1.0).apply { role = NodeRole.INPUT; label = "a" }
    val b = ForwardPassNode(2.0).apply { role = NodeRole.INPUT; label = "b" }
    val c = (a + b).relu()
    // Print MLIR
    val mlir = StableHloExporter.export(outputs = listOf(c), inputs = listOf(a, b))
    println("==== relu(a + b) ====")
    println(mlir)
    return c
}

fun buildLongerChain(): AutoDiffNode {
    val a = ForwardPassNode(3.0).apply { role = NodeRole.INPUT; label = "a" }
    val b = ForwardPassNode(4.0).apply { role = NodeRole.PARAM; label = "b" }
    // A slightly larger chain: relu(exp(a * b + 2.0)) / (a - b)
    val mul = a * b
    val add = mul + 2.0
    val relu = (add).relu()
    // No direct exp() method, create node with op "exp" so exporter maps it
    val expNode = ForwardPassNode(kotlin.math.E, listOf(relu as ForwardPassNode), "exp")
    val denom = a - b
    val out = expNode / denom

    val mlirArgs = StableHloExporter.export(outputs = listOf(out), inputs = listOf(a, b), paramsAsArgs = true)
    val mlirConsts = StableHloExporter.export(outputs = listOf(out), inputs = emptyList(), paramsAsArgs = false)

    println("==== longer chain (params as args) ====")
    println(mlirArgs)
    println("==== longer chain (params as consts) ====")
    println(mlirConsts)

    return out
}

fun main() {
    buildReluAdd()
    buildLongerChain()
}
