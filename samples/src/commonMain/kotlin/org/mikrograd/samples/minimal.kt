package org.mikrograd.samples

import org.mikrograd.diff.*
import org.mikrograd.utils.drawDot

fun loss(X: Array<DoubleArray>, y: DoubleArray, model: MLP): Pair<Value, Double> {
    val scores: List<Value> = X.map { xrow -> model(xrow.toList()).first() }

    // mean square error
    val values: List<Value> = y.zip(scores) { actual: Double, predicted: Value -> (Value(actual) - predicted).pow(2.0) }
    val mse = values.fold(Value(0.0)) { acc, value -> acc + value } / values.size

    return Pair(mse, 0.0)
}

fun main() {
    // simple arithmetic graph examples
    val c = Value(3.0, label = "a") + Value(2.0, label = "b")
    drawDot(c).toFile("a_plus_b.dot")

    val d = Value(3.0, label = "a") * Value(2.0, label = "b")
    drawDot(d).toFile("a_times_b.dot")

    // A minimal MLP demo
    val model = MLP(1, listOf(1, 1, 1)) // 3 layers: 1->1->1->1
    val X = arrayOf(doubleArrayOf(1.0))
    val y = doubleArrayOf(2.0)

    val prediction = model.invoke(X[0].toList())[0]
    drawDot(prediction).toFile("model.dot")

    val (l, _) = loss(X, y, model)
    drawDot(l).toFile("loss.dot")

    model.zeroGrad()
    l.backward()
    drawDot(l, true).toFile("back.dot")
}