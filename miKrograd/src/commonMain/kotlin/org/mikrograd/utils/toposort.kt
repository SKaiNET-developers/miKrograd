package org.mikrograd.utils

import org.mikrograd.diff.AutoDiffNode

/**
 * Compute a topological order for a DAG defined by AutoDiffNode children edges (child -> parent).
 * Starting from the given output nodes, visits children first to ensure producers precede consumers.
 * Throws IllegalArgumentException on cycles.
 */
fun topoOrder(outputs: Collection<AutoDiffNode>): List<AutoDiffNode> {
    // Colors: 0 = unvisited, 1 = visiting, 2 = done
    val color = mutableMapOf<Long, Int>()
    val byId = mutableMapOf<Long, AutoDiffNode>()
    outputs.forEach { seed ->
        // Collect reachable subgraph lazily during DFS
        byId[seed.stableId] = seed
    }

    val order = ArrayList<AutoDiffNode>()

    fun dfs(v: AutoDiffNode) {
        val id = v.stableId
        val c = color[id] ?: 0
        if (c == 1) throw IllegalArgumentException("Cycle detected at node id=$id label=${v.label}")
        if (c == 2) return
        color[id] = 1
        // visit children (operands) first to ensure they appear earlier in order
        for (child in v.children) {
            byId[child.stableId] = child
            dfs(child)
        }
        color[id] = 2
        order.add(v)
    }

    outputs.forEach { dfs(it) }
    return order
}
