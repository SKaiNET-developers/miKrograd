package org.mikrograd.export

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertContains
import org.mikrograd.diff.*

private fun normalizeMlir(s: String): String {
    // Replace SSA temp names like %n123 or %n45_zero with %tmp
    val s1 = s.replace(Regex("%n[0-9]+(?:_zero)?"), "%tmp")
    // Collapse whitespace and trim
    return s1.replace(Regex("\\s+"), " ").trim()
}

class StableHloExporterTest {

    private val typeStr = "tensor<f64>"

    @Test
    fun testAdd() {
        val a = ForwardPassNode(1.0).apply { role = NodeRole.INPUT; label = "a" }
        val b = ForwardPassNode(2.0).apply { role = NodeRole.INPUT; label = "b" }
        val c = a + b
        val mlir = StableHloExporter.export(outputs = listOf(c as AutoDiffNode), inputs = listOf(a, b))
        val got = normalizeMlir(mlir)
        val expected = normalizeMlir("""
            module {
              func.func @forward(%arg0: $typeStr, %arg1: $typeStr) -> ($typeStr) {
                %tmp = stablehlo.add %arg0, %arg1 : $typeStr
                func.return %tmp : ($typeStr)
              }
            }
        """.trimIndent())
        assertEquals(expected, got)
    }

    @Test
    fun testSubAndOrder() {
        val a = ForwardPassNode(5.0).apply { role = NodeRole.INPUT }
        val b = ForwardPassNode(3.0).apply { role = NodeRole.INPUT }
        val c = a - b
        val mlir = StableHloExporter.export(outputs = listOf(c as AutoDiffNode), inputs = listOf(a, b))
        val got = normalizeMlir(mlir)
        assertContains(got, "stablehlo.subtract %arg0, %arg1 : $typeStr")
    }

    @Test
    fun testMul() {
        val a = ForwardPassNode(2.0).apply { role = NodeRole.INPUT }
        val b = ForwardPassNode(4.0).apply { role = NodeRole.INPUT }
        val c = a * b
        val mlir = StableHloExporter.export(outputs = listOf(c as AutoDiffNode), inputs = listOf(a, b))
        val got = normalizeMlir(mlir)
        assertContains(got, "stablehlo.multiply %arg0, %arg1 : $typeStr")
    }

    @Test
    fun testDiv() {
        val a = ForwardPassNode(8.0).apply { role = NodeRole.INPUT }
        val b = ForwardPassNode(2.0).apply { role = NodeRole.INPUT }
        val c = a / b
        val mlir = StableHloExporter.export(outputs = listOf(c as AutoDiffNode), inputs = listOf(a, b))
        val got = normalizeMlir(mlir)
        assertContains(got, "stablehlo.divide %arg0, %arg1 : $typeStr")
    }

    @Test
    fun testNeg() {
        val a = ForwardPassNode(3.0).apply { role = NodeRole.INPUT }
        val c = -a
        val mlir = StableHloExporter.export(outputs = listOf(c), inputs = listOf(a))
        val got = normalizeMlir(mlir)
        assertContains(got, "stablehlo.negate %arg0 : $typeStr")
    }

    @Test
    fun testPow() {
        val a = ForwardPassNode(3.0).apply { role = NodeRole.INPUT }
        val c = a pow 2.0
        val mlir = StableHloExporter.export(outputs = listOf(c), inputs = listOf(a))
        val got = normalizeMlir(mlir)
        assertContains(got, "stablehlo.power %arg0 : $typeStr").also { /* unary power shows one operand line */ }
    }

    @Test
    fun testTanh() {
        val a = ForwardPassNode(0.5).apply { role = NodeRole.INPUT }
        val c = a.tanh()
        val mlir = StableHloExporter.export(outputs = listOf(c), inputs = listOf(a))
        val got = normalizeMlir(mlir)
        assertContains(got, "stablehlo.tanh %arg0 : $typeStr")
    }

    @Test
    fun testRelu() {
        val a = ForwardPassNode(-1.0).apply { role = NodeRole.INPUT }
        val c = a.relu()
        val mlir = StableHloExporter.export(outputs = listOf(c), inputs = listOf(a))
        val got = normalizeMlir(mlir)
        // maximum with zero constant
        assertContains(got, "stablehlo.constant dense<0.0> : $typeStr")
        assertContains(got, "stablehlo.maximum %arg0, %tmp : $typeStr")
    }

    @Test
    fun testExpAndLogManual() {
        val a = ForwardPassNode(1.0).apply { role = NodeRole.INPUT }
        val expNode = ForwardPassNode(kotlin.math.E, listOf(a), "exp")
        val logNode = ForwardPassNode(0.0, listOf(a), "log")

        run {
            val mlir = StableHloExporter.export(outputs = listOf(expNode), inputs = listOf(a))
            val got = normalizeMlir(mlir)
            assertContains(got, "stablehlo.exponential %arg0 : $typeStr")
        }
        run {
            val mlir = StableHloExporter.export(outputs = listOf(logNode), inputs = listOf(a))
            val got = normalizeMlir(mlir)
            assertContains(got, "stablehlo.log %arg0 : $typeStr")
        }
    }

    @Test
    fun testParamsAsArgsPolicyTrueVsFalse() {
        val a = ForwardPassNode(1.0).apply { role = NodeRole.PARAM; label = "a" }
        val b = ForwardPassNode(2.0).apply { role = NodeRole.PARAM; label = "b" }
        val c = a + b

        // As args
        val mlirArgs = StableHloExporter.export(outputs = listOf(c as AutoDiffNode), inputs = listOf(a, b), paramsAsArgs = true)
        val gotArgs = normalizeMlir(mlirArgs)
        assertContains(gotArgs, "func.func @forward(%arg0: $typeStr, %arg1: $typeStr) -> ($typeStr)")
        // No constants for params expected here
        // As constants
        val mlirConsts = StableHloExporter.export(outputs = listOf(c as AutoDiffNode), inputs = emptyList(), paramsAsArgs = false)
        val gotConsts = normalizeMlir(mlirConsts)
        assertContains(gotConsts, "func.func @forward() -> ($typeStr)")
        assertContains(gotConsts, "stablehlo.constant dense<1.0> : $typeStr")
        assertContains(gotConsts, "stablehlo.constant dense<2.0> : $typeStr")
    }
}
