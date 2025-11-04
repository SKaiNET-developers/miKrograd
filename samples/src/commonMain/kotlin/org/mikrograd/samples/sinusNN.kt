package org.mikrograd.samples

import org.mikrograd.diff.*
import kotlin.math.PI
import kotlin.math.sin

private fun trainSine(model: MLP, epochs: Int = 100, lr: Double = 0.1) {
    val X: List<Double> = List(100) { index -> index.toDouble() / (100 - 1) * (PI / 2) }
    val y: List<Value> = X.mapIndexed { idx, x -> Value(sin(x), label = "y$idx") }

    repeat(epochs) {
        // forward propagation
        val ypred: List<Value> = X.map { x -> model(listOf(x)).first() }

        // MSE loss
        val loss: Value = y.zip(ypred) { ygt, yout -> (ygt - yout).pow(2.0) }
            .fold(Value(0.0)) { acc, v -> acc + v } / X.size

        model.zeroGrad()
        loss.backward()

        // SGD step
        model.parameters().forEach { p -> p.data += -lr * p.grad }

        if (it % 10 == 0) println("epoch=$it loss=${loss.data}")
    }
}

private fun MLP.nsin(d: Double) = invoke(listOf(d))[0].data

fun main() {
    val model = MLP(1, listOf(16, 16, 1))
    println("before: sin(pi/2)~=${model.nsin(PI / 2)}")
    trainSine(model)
    println("after: sin(pi/2)~=${model.nsin(PI / 2)}")
}


