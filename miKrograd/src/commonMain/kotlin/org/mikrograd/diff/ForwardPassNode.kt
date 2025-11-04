package org.mikrograd.diff

import kotlin.math.exp
import kotlin.math.pow

/**
 * ForwardValue class that only stores data needed for forward pass operations.
 * This class doesn't include gradient information to save memory when only forward pass is needed.
 */
open class ForwardPassNode(
    override var data: Double,
    val _children: List<ForwardPassNode> = listOf(),
    private val _op: String = "",
    override var label: String = "",
    // Metadata for StableHLO export
    override val stableId: Long = nextStableId(),
    override val opKind: OpKind = if (_op.isEmpty()) OpKind.INPUT else OpKind.fromOpString(_op),
    override var role: NodeRole = if (_children.isEmpty() && _op.isEmpty()) NodeRole.PARAM else NodeRole.INTERMEDIATE,
    override var elementType: ElementType = ElementType.f64,
    override var shape: IntArray = intArrayOf(),
    override var inputsIds: List<Long> = _children.map { it.stableId },
    override var constLiteral: Double? = null
) : AutoDiffNode {
    val forwardChildren: List<ForwardPassNode>
        get() = _children

    @Suppress("UNCHECKED_CAST")
    override val children: List<AutoDiffNode>
        get() = _children as List<AutoDiffNode>

    override val op: String
        get() = _op

    // Value implementation
    override operator fun plus(other: AutoDiffNode): AutoDiffNode {
        return if (other is ForwardPassNode) {
            plus(other)
        } else {
            // This should not happen in normal usage, but we need to handle it for the interface
            ForwardPassNode(data + other.data, listOf(this), "+", label = "")
        }
    }

    override operator fun times(other: AutoDiffNode): AutoDiffNode {
        return if (other is ForwardPassNode) {
            times(other)
        } else {
            // This should not happen in normal usage, but we need to handle it for the interface
            ForwardPassNode(data * other.data, listOf(this), "*", label = "")
        }
    }

    override operator fun minus(other: AutoDiffNode): AutoDiffNode {
        return if (other is ForwardPassNode) {
            minus(other)
        } else {
            // This should not happen in normal usage, but we need to handle it for the interface
            ForwardPassNode(data - other.data, listOf(this), "-", label = "")
        }
    }

    override operator fun div(other: AutoDiffNode): AutoDiffNode {
        return if (other is ForwardPassNode) {
            div(other)
        } else {
            // This should not happen in normal usage, but we need to handle it for the interface
            ForwardPassNode(data / other.data, listOf(this), "/", label = "")
        }
    }

    open operator fun plus(other: ForwardPassNode): ForwardPassNode {
        if (other is BackpropNode) {
            return other.plus(this)
        }
        return ForwardPassNode(
            data + other.data,
            listOf(this, other),
            "+",
            label = "",
            opKind = OpKind.ADD
        )
    }

    open operator fun times(other: ForwardPassNode): ForwardPassNode {
        if (other is BackpropNode) {
            return other.times(this)
        }
        return ForwardPassNode(
            data * other.data,
            listOf(this, other),
            "*",
            label = "",
            opKind = OpKind.MUL
        )
    }

    override infix fun pow(other: Double): AutoDiffNode {
        return ForwardPassNode(data.pow(other), listOf(this), "^$other", opKind = OpKind.POW)
    }

    override fun relu(): AutoDiffNode {
        return ForwardPassNode(if (data < 0) 0.0 else data, listOf(this), "ReLU", label = "Relu(${this.label})", opKind = OpKind.RELU)
    }

    override fun tanh(): AutoDiffNode {
        val t = (exp(2 * data) - 1) / (exp(2 * data) + 1)
        return ForwardPassNode(t, listOf(this), "tanh", label = "tanh(${this.label})", opKind = OpKind.TANH)
    }

    override fun sigmoid(): AutoDiffNode {
        return ForwardPassNode(1.0 / (1.0 + exp(-data)), listOf(this), "sigmoid", label = "sigmoid(${this.label})")
    }

    override operator fun unaryMinus(): AutoDiffNode = ForwardPassNode(-data, listOf(this), "neg", label = "-$label", opKind = OpKind.NEG)

    open operator fun minus(other: ForwardPassNode): AutoDiffNode {
        if (other is BackpropNode) {
            return other.unaryMinus().plus(this)
        }
        return ForwardPassNode(
            data - other.data,
            listOf(this, other),
            "-",
            label = "",
            opKind = OpKind.SUB
        )
    }

    override operator fun plus(other: Int): AutoDiffNode {
        val c = ForwardPassNode(other.toDouble(), _op = "const")
        c.constLiteral = other.toDouble()
        c.role = NodeRole.CONST
        return this + c
    }
    override operator fun plus(other: Double): AutoDiffNode {
        val c = ForwardPassNode(other, _op = "const")
        c.constLiteral = other
        c.role = NodeRole.CONST
        return this + c
    }

    override operator fun div(other: Int): AutoDiffNode {
        val c = ForwardPassNode(other.toDouble(), _op = "const")
        c.constLiteral = other.toDouble()
        c.role = NodeRole.CONST
        return this / c
    }
    override operator fun div(other: Double): AutoDiffNode {
        val c = ForwardPassNode(other, _op = "const")
        c.constLiteral = other
        c.role = NodeRole.CONST
        return this / c
    }
    open operator fun div(other: ForwardPassNode): AutoDiffNode {
        if (other is BackpropNode) {
            return other.pow(-1.0).times(this)
        }
        return ForwardPassNode(
            data / other.data,
            listOf(this, other),
            "/",
            label = "",
            opKind = OpKind.DIV
        )
    }

    override operator fun times(other: Int): AutoDiffNode {
        val c = ForwardPassNode(other.toDouble(), _op = "const")
        c.constLiteral = other.toDouble()
        c.role = NodeRole.CONST
        return this.times(c)
    }
    override operator fun times(other: Double): AutoDiffNode {
        val c = ForwardPassNode(other, _op = "const")
        c.constLiteral = other
        c.role = NodeRole.CONST
        return this.times(c)
    }

    override fun toString(): String = "ForwardNode(data=$data, op=$_op, label='$label')"

    /**
     * Convert this ForwardValue to a BackwardValue when gradient information is needed.
     * This will be implemented in a separate class.
     */
}

// Extension functions for Double and Int to seamlessly interact with ForwardValue instances
operator fun Int.plus(value: ForwardPassNode): AutoDiffNode = ForwardPassNode(this.toDouble(), _op = "") + value
operator fun Double.plus(value: ForwardPassNode): AutoDiffNode = ForwardPassNode(this, _op = "") + value

operator fun Int.times(value: ForwardPassNode): AutoDiffNode = ForwardPassNode(this.toDouble(), _op = "") * value
operator fun Double.times(value: ForwardPassNode): AutoDiffNode = ForwardPassNode(this, _op = "") * value

operator fun Int.minus(value: ForwardPassNode): AutoDiffNode = ForwardPassNode(this.toDouble(), _op = "") - value
operator fun Double.minus(value: ForwardPassNode): AutoDiffNode = ForwardPassNode(this, _op = "") - value

operator fun Int.div(value: ForwardPassNode): AutoDiffNode = ForwardPassNode(this.toDouble(), _op = "") / value
operator fun Double.div(value: ForwardPassNode): AutoDiffNode = ForwardPassNode(this, _op = "") / value
