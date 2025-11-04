package org.mikrograd.diff

/**
 * Value interface is values holder interface and defines all operations for automatic differentiation.
 * This allows for more flexibility in implementation and clearer API contract.
 */
// ---- StableHLO export metadata types ----
enum class OpKind {
    INPUT, PARAM, CONST, ADD, SUB, MUL, DIV, NEG, POW, TANH, EXP, LOG, RELU, OUTPUT;
    companion object {
        fun fromOpString(op: String): OpKind = when {
            op == "+" -> ADD
            op == "-" -> SUB
            op == "*" -> MUL
            op == "/" -> DIV
            op.equals("neg", ignoreCase = true) -> NEG
            op.startsWith("^") -> POW
            op.equals("tanh", ignoreCase = true) -> TANH
            op.equals("sigmoid", ignoreCase = true) -> LOG
            op.equals("ReLU", ignoreCase = true) -> RELU
            op.equals("exp", ignoreCase = true) -> EXP
            op.equals("log", ignoreCase = true) -> LOG
            op.equals("const", ignoreCase = true) -> CONST
            op.isEmpty() -> CONST
            else -> CONST
        }
    }
}

enum class NodeRole { INPUT, PARAM, CONST, INTERMEDIATE, OUTPUT }

enum class ElementType { f32, f64 }

// Global stable id generator (within a process)
private object StableIdGen { var counter: Long = 1 }
fun nextStableId(): Long = StableIdGen.counter++

interface AutoDiffNode {
    /** The data value */
    var data: Double

    /** The label for this value */
    var label: String

    /** The operation that produced this value */
    val op: String

    /** The child nodes in the computational graph */
    val children: List<AutoDiffNode>

    // ---- Metadata for export ----
    val stableId: Long
    val opKind: OpKind
    var role: NodeRole
    var elementType: ElementType
    var shape: IntArray
    var inputsIds: List<Long>
    var constLiteral: Double?

    /** Addition operation */
    operator fun plus(other: AutoDiffNode): AutoDiffNode
    operator fun plus(other: Int): AutoDiffNode
    operator fun plus(other: Double): AutoDiffNode

    /** Multiplication operation */
    operator fun times(other: AutoDiffNode): AutoDiffNode
    operator fun times(other: Int): AutoDiffNode
    operator fun times(other: Double): AutoDiffNode

    /** Subtraction operation */
    operator fun minus(other: AutoDiffNode): AutoDiffNode
    operator fun unaryMinus(): AutoDiffNode

    /** Division operation */
    operator fun div(other: AutoDiffNode): AutoDiffNode
    operator fun div(other: Int): AutoDiffNode
    operator fun div(other: Double): AutoDiffNode

    /** Power operation */
    infix fun pow(other: Double): AutoDiffNode

    /** Activation functions */
    fun relu(): AutoDiffNode
    fun tanh(): AutoDiffNode
    fun sigmoid(): AutoDiffNode

    /** Backward pass for gradient computation */
    fun backward() {
        // Default empty implementation
    }
}
