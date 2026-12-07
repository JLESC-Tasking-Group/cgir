/*
** Copyright 2024,2025 INRIA
**
** Contributors :
** Romain PEREIRA, rpereira@anl.gov
**
** This software is a computer program whose purpose is to execute
** blas subroutines on multi-GPUs system.
**
** This software is governed by the CeCILL-C license under French law and
** abiding by the rules of distribution of free software.  You can  use,
** modify and/ or redistribute the software under the terms of the CeCILL-C
** license as circulated by CEA, CNRS and INRIA at the following URL
** "http://www.cecill.info".

** As a counterpart to the access to the source code and  rights to copy,
** modify and redistribute granted by the license, users are provided only
** with a limited warranty  and the software's author,  the holder of the
** economic rights,  and the successive licensors  have only  limited
** liability.

** In this respect, the user's attention is drawn to the risks associated
** with loading,  using,  modifying and/or developing or reproducing the
** software by the user in light of its specific status of free software,
** that may mean  that it is complicated to manipulate,  and  that  also
** therefore means  that it is reserved for developers  and  experienced
** professionals having in-depth computer knowledge. Users are therefore
** encouraged to load and test the software's suitability as regards their
** requirements in conditions enabling the security of their systems and/or
** data to be ensured and,  more generally, to use and operate it in the
** same conditions as regards security.

** The fact that you are presently reading this means that you have had
** knowledge of the CeCILL-C license and that you accept its terms.
**/

#ifndef __CGIR_COMMAND_GRAPH_HPP__
# define __CGIR_COMMAND_GRAPH_HPP__

# include <cgir/bitset2d.hpp>
# include <cgir/command-graph-pass.hpp>
# include <cgir/command-type.hpp>
# include <cgir/device-type.hpp>
# include <cgir/namespace.hpp>

# include <algorithm>
# include <atomic>
# include <functional>
# include <list>
# include <queue>
# include <stack>
# include <vector>

# include <assert.h>
# include <stdio.h>
# include <stdint.h>

CGIR_NAMESPACE_BEGIN

/* struct command_t exists */
struct command_t;
struct command_graph_node_t;
struct command_graph_t;

/**
 *  Out-of-line optimization dispatcher.
 *
 *  This is THE public boundary for running optimization passes. It is defined
 *  in the CGIR shared library and dispatches either to the legacy C++ passes
 *  or (when built with CGIR_USE_MLIR) to the MLIR `cg` dialect pipeline.
 *
 *  Crucially, its signature exposes no MLIR type, so consumers of CGIR (e.g.
 *  XKRT) never need to see or link MLIR: the whole MLIR machinery is hidden
 *  behind this function inside libcgir.
 */
void command_graph_optimize(command_graph_t * cg, command_graph_pass_t pass);

/* Integer type to use for indexing command graph nodes */
typedef size_t command_graph_node_index_t;

/* Integer type to use for walk ids.
 *
 * A walk marks a node visited by stamping it with the id of the walk in
 * progress. The id must therefore be unique among all walks a node can ever
 * take part in -- and a node takes part in the walks of every graph that can
 * reach it, not just of the one that allocated it: the `sequence` and `pack`
 * passes build sub-graphs that REUSE the parent's nodes. A per-graph counter
 * would restart at zero in each fresh sub-graph and re-issue ids that its
 * shared nodes still carry from the parent's last walk, which reads as
 * "already visited" and silently truncates the traversal.
 *
 * So the counter is process-wide (command_graph_walk_id_next), and 64 bits
 * wide so it cannot wrap back onto a live id. 0 is never issued and is the
 * value a fresh node starts at. */
typedef uint64_t command_graph_walk_id_t;

/* Issues the stamp for one walk. Incremented once per walk, not per node. */
extern std::atomic<command_graph_walk_id_t> command_graph_walk_id_next;

/* Issues each node its creation index: a recorded graph creates its nodes in
 * program order, which the `pack` strategies of CGIR_PACK_STRATEGY replay. */
inline std::atomic<uint64_t> command_graph_node_creation_next{0};

enum command_graph_walk_search_t
{
    COMMAND_GRAPH_WALK_SEARCH_DFS,
    COMMAND_GRAPH_WALK_SEARCH_BFS
};

enum command_graph_walk_order_t
{
    COMMAND_GRAPH_WALK_ORDER_PRE,
    COMMAND_GRAPH_WALK_ORDER_POST
};

/* Optimize contractions with hints */
enum command_graph_contraction_hint_t
{
    /* u,v, are false-twins */
    COMMAND_GRAPH_CONTRACTION_HINT_FALSE_TWINS  = (1 << 0),

    /* u,v are a sequence u -> v, with
     *  - 'u' having a single successor   (v)
     *  - 'v' having a single predecessor (u) */
    COMMAND_GRAPH_CONTRACTION_HINT_U_V_SERIAL = (1 << 1),
    COMMAND_GRAPH_CONTRACTION_HINT_V_U_SERIAL = (1 << 2),

    /* Contract {u,v} in place to that u := u (+) v, return u.
     * Else, return a new node w != u */
    COMMAND_GRAPH_CONTRACTION_HINT_INPLACE      = (1 << 3)
};

inline constexpr command_graph_contraction_hint_t
operator|(command_graph_contraction_hint_t a, command_graph_contraction_hint_t b)
{
    return static_cast<command_graph_contraction_hint_t>(
        static_cast<int>(a) | static_cast<int>(b)
    );
}

/* type of nodes in a command graph */
typedef enum    command_graph_node_type_t
{
    /* an empty control node, to reduce complexity */
    COMMAND_GRAPH_NODE_TYPE_EMPTY,

    /* a command */
    COMMAND_GRAPH_NODE_TYPE_COMMAND,

    /* a command graph */
    COMMAND_GRAPH_NODE_TYPE_COMMAND_GRAPH,

    /* a condition */
    COMMAND_GRAPH_NODE_TYPE_CONDITION

}               command_graph_node_type_t;

struct command_graph_t;

/* a node */
struct command_graph_node_t
{
    /* the device that must execute the command */
    device_unique_id_t device_unique_id;

    /* the list of predecessor commands */
    std::list<command_graph_node_t *> predecessors;

    /* the list of successor commands */
    std::list<command_graph_node_t *> successors;

    /* index in the last iterator returned */
    command_graph_node_index_t iterator_index;

    /* dfs id */
    command_graph_walk_id_t walk_id;

    /* the type of the node */
    command_graph_node_type_t type;

    union {
        /* the command (if COMMAND_GRAPH_NODE_TYPE_COMMAND) */
        command_t * command;

        /* the command graph (if COMMAND_GRAPH_NODE_TYPE_COMMAND_GRAPH) */
        command_graph_t * graph;

        /* the condition node info (if COMMAND_GRAPH_NODE_TYPE_CONDITION) */
        // TODO
    };

    /* creation index (command_graph_node_creation_next) */
    uint64_t creation_index;

    /* constructor/destructor */
    command_graph_node_t(
        const device_unique_id_t device_unique_id,
        const command_graph_node_type_t type
    ) :
        device_unique_id(device_unique_id),
        predecessors(),
        successors(),
        iterator_index(0),
        walk_id(0),
        type(type),
        creation_index(command_graph_node_creation_next.fetch_add(1, std::memory_order_relaxed))
    {}

    command_graph_node_t(
        const device_unique_id_t device_unique_id
    ) :
        command_graph_node_t(device_unique_id, COMMAND_GRAPH_NODE_TYPE_EMPTY)
    {}

    command_graph_node_t(
        const command_graph_node_type_t type
    ) :
        command_graph_node_t(CGIR_UNSPECIFIED_DEVICE_UNIQUE_ID, type)
    {}

    command_graph_node_t(void) :
        command_graph_node_t(CGIR_UNSPECIFIED_DEVICE_UNIQUE_ID, COMMAND_GRAPH_NODE_TYPE_EMPTY)
    {}

    command_graph_node_t(
        const device_unique_id_t device_unique_id,
        command_t * command
    ) :
        command_graph_node_t(device_unique_id, COMMAND_GRAPH_NODE_TYPE_COMMAND)
    {
        this->command = command;
    }

    /* insert this node to precede the passed node */
    inline void
    precedes(command_graph_node_t * succ)
    {
        this->successors.push_back(succ);
        succ->predecessors.push_back(this);
    }

    /* insert this node to succeed the passed node */
    inline void
    succeed(command_graph_node_t * pred)
    {
        pred->precedes(this);
    }

    inline void
    foreach_predecessor(std::function<void(command_graph_node_t * pred)> f)
    {
        for (command_graph_node_t * node : this->predecessors)
        {
            assert(node != this); // DAG
            f(node);
        }
    }

    inline void
    foreach_successor(std::function<void(command_graph_node_t * succ)> f)
    {
        for (command_graph_node_t * node : this->successors)
        {
            assert(node != this); // DAG
            f(node);
        }
    }

    template <command_graph_walk_search_t    search    = COMMAND_GRAPH_WALK_SEARCH_DFS,
              command_graph_walk_order_t     order     = COMMAND_GRAPH_WALK_ORDER_PRE>
    inline void
    walk(std::function<void(command_graph_node_t * node)> f)
    {
        if constexpr(search == COMMAND_GRAPH_WALK_SEARCH_DFS)
        {
            std::function<void(command_graph_node_t *)> reach = [&] (command_graph_node_t * node)
            {
                assert(node->walk_id == this->walk_id);

                if constexpr(order == COMMAND_GRAPH_WALK_ORDER_PRE)
                    f(node);

                for (command_graph_node_t * succ : node->successors)
                {
                    if (succ->walk_id == this->walk_id)
                        continue ;
                    succ->walk_id = this->walk_id;
                    reach(succ);
                }

                if constexpr(order == COMMAND_GRAPH_WALK_ORDER_POST)
                    f(node);
            };
            reach(this);
        }
        else
        {
            static_assert(search == COMMAND_GRAPH_WALK_SEARCH_BFS);
            static_assert(order  == COMMAND_GRAPH_WALK_ORDER_PRE);

            std::queue<command_graph_node_t *> q;
            q.push(this);

            while (!q.empty())
            {
                command_graph_node_t * node = q.front();
                q.pop();

                assert(node->walk_id == this->walk_id);
                f(node);

                for (command_graph_node_t * succ : node->successors)
                {
                    if (succ->walk_id == this->walk_id)
                        continue ;
                    succ->walk_id = this->walk_id;
                    q.push(succ);
                }
            }
        }
    }
};

/* Allocator types */
typedef command_t *             (*command_constructor_t)           (command_graph_t * cg, const command_type_t type);
typedef command_graph_node_t *  (*command_graph_node_constructor_t)(command_graph_t * cg, const device_unique_id_t device_unique_id, const command_graph_node_type_t type);
typedef command_graph_t *       (*command_graph_constructor_t)     (command_graph_t * cg, command_graph_node_t * entry, command_graph_node_t * exit);

/**
 *  Represent a graph of commands to execute.
 */
struct command_graph_t
{
    /* entry and exit nodes */
    command_graph_node_t * entry;
    command_graph_node_t * exit;

    /* true iff this graph is a linear chain (A -> B -> ... -> Z) of PROG
     * commands whose launch mode is TASK_SPAWN (i.e. a sequence of OpenMP
     * tasks). Set by the pack pass on a pack's sub-graph; lets the runtime
     * replay the whole graph as a single "super" task instead of one task per
     * command. */
    bool is_serial = false;

    /* Set by the `critical-path` pass when some command of the graph has no
     * measured duration (it weighed 0). A runtime may time the commands and
     * run the pass again, or clear the flag. */
    bool durations_wanted = false;

    /** Methods to allocate command, nodes and graphs */
    command_constructor_t command_new;

    /* Create a new command graph node */
    command_graph_node_constructor_t command_graph_node_new;

    /* Create a new command graph */
    command_graph_constructor_t command_graph_new;

    /* Initialize the graph and its entry/exit nodes.
     *
     * If 'entry' and 'exit' are both provided, they are used as-is as the graph's
     * source/sink (no allocation, no entry->exit edge) -- e.g. the sequence pass
     * reuses a chain's head/tail. Otherwise (both null) fresh EMPTY control nodes
     * are allocated and linked, as usual. */
    inline void
    init(
        command_constructor_t command_new,
        command_graph_node_constructor_t command_graph_node_new,
        command_graph_constructor_t command_graph_new,
        command_graph_node_t * entry = nullptr,
        command_graph_node_t * exit  = nullptr
    ) {
        this->command_new = command_new;
        this->command_graph_node_new = command_graph_node_new;
        this->command_graph_new = command_graph_new;

        assert((entry == nullptr) == (exit == nullptr)); /* both or neither */
        if (entry)
        {
            assert(entry->predecessors.size() == 0);
            assert(exit->successors.size()    == 0);
            this->entry = entry;
            this->exit  = exit;
        }
        else
        {
            this->entry = this->command_graph_node_new(this, CGIR_UNSPECIFIED_DEVICE_UNIQUE_ID, COMMAND_GRAPH_NODE_TYPE_EMPTY);
            this->exit  = this->command_graph_node_new(this, CGIR_UNSPECIFIED_DEVICE_UNIQUE_ID, COMMAND_GRAPH_NODE_TYPE_EMPTY);
            assert(this->entry);
            assert(this->exit);
            this->entry->precedes(this->exit);
        }
        this->is_serial = false;
    }

    /* coherence checks */
    void coherence_checks(void);

    /* Legacy C++ (POD) pass implementations (in src/pod/).
     * These remain available for A/B parity testing against the MLIR pipeline. */
    # define DEF(ENUM, FUNC, NAME, MK) void FUNC(void);
    CGIR_FORALL_COMMAND_GRAPH_PASS(DEF);
    # undef DEF

    /* Run the legacy C++ pass directly (no MLIR). Used as the fallback path and
     * for A/B parity testing. */
    inline void
    optimize_legacy(command_graph_pass_t pass)
    {
        switch (pass)
        {
            # define DEF(ENUM, FUNC, NAME, MK) case(ENUM): { this->FUNC(); break; }
            CGIR_FORALL_COMMAND_GRAPH_PASS(DEF);
            # undef DEF
            default:
            {
                fprintf(stderr, "Pass not existing\n");
                abort();
            }
        }
    }

    /* Run an optimization pass. Routes through the out-of-line dispatcher, which
     * selects the MLIR pipeline or the legacy passes (see command_graph_optimize). */
    inline void
    optimize(command_graph_pass_t pass)
    {
        command_graph_optimize(this, pass);
    }

    /* Run a set of optimization passes in a single call. Enabled passes are applied
     * in the canonical pipeline order (their declaration order in
     * CGIR_FORALL_COMMAND_GRAPH_PASS), regardless of the order of the bits. Build
     * `passes` by OR-ing the COMMAND_GRAPH_PASS_*_BIT constants. */
    inline void
    optimize(command_graph_pass_set_t passes)
    {
        for (int p = 0; p < COMMAND_GRAPH_PASS_MAX; ++p)
        {
            const command_graph_pass_t pass = (command_graph_pass_t) p;
            if ((passes & command_graph_pass_bit(pass)) != 0)
                command_graph_optimize(this, pass);
        }
    }

    /* get entry node */
    inline command_graph_node_t *
    node_get_entry(void)
    {
        return this->entry;
    }

    /* get exit node */
    inline command_graph_node_t *
    node_get_exit(void)
    {
        return this->exit;
    }

    /* set entry node */
    inline void
    node_set_entry(command_graph_node_t * node)
    {
        assert(node->predecessors.size() == 0);
        this->entry = node;
    }

    /* set exit node */
    inline void
    node_set_exit(command_graph_node_t * node)
    {
        assert(node->successors.size() == 0);
        this->exit = node;
    }

    /* return true if u and v are false twins (i.e., have the same
     * neighborhood, and are not connected) */
    inline bool
    are_false_twins(
        command_graph_node_t * u,
        command_graph_node_t * v
    ) {
        return (std::is_permutation(u->predecessors.begin(), u->predecessors.end(), v->predecessors.begin(), v->predecessors.end()) &&
                std::is_permutation(u->successors.begin(),   u->successors.end(),   v->successors.begin(),   v->successors.end()));
    }

    inline bool
    are_serial(
        command_graph_node_t * u,
        command_graph_node_t * v
    ) {
        return (u->successors.size() == 1 && u->successors.front() == v) &&
            (v->predecessors.size() == 1 && v->predecessors.front() == u);
    }

    /* remove a node */
    inline void
    remove(command_graph_node_t * u)
    {
        /* remove every edges to u */
        for (command_graph_node_t * pred : u->predecessors)
            pred->successors.erase(std::find(pred->successors.begin(), pred->successors.end(), u));

        for (command_graph_node_t * succ : u->successors)
            succ->predecessors.erase(std::find(succ->predecessors.begin(), succ->predecessors.end(), u));

        /* connect u's predecessors with u's successors */
        for (command_graph_node_t * pred : u->predecessors)
        {
            for (command_graph_node_t * succ : u->successors)
            {
                /* only add if they are not already connected */
                auto it = std::find(pred->successors.begin(), pred->successors.end(), succ);
                if (it == pred->successors.end())
                    pred->precedes(succ);
            }
        }
    }

    /**
     *  Contract 2 nodes of the graph.
     *  If hints are set, it accelerates this routine.
     *
     *  You may provide these if the nodes {u,v} matches
     *      - COMMAND_GRAPH_CONTRACTION_HINT_FALSE_TWINS    u    v
     *      - COMMAND_GRAPH_CONTRACTION_HINT_U_V_SERIAL   u -> v
     *      - COMMAND_GRAPH_CONTRACTION_HINT_V_U_SERIAL   v -> u
     *
     *  You may provide
     *      - COMMAND_GRAPH_CONTRACTION_HINT_INPLACE
     *  to contract inplace of u.
     *
     *  If COMMAND_GRAPH_CONTRACTION_HINT_FALSE_TWINS is provided,
     *    u,v are contracted 'inplace' of u and u is returned.
     *    accessing v's precedessor/successor lists becomes UB
     *  Else
     *    a new node w is spawned as the contraction of u,v.
     *    accessing u's or v's predecessor/successor lists becomes UB.
     */
    template <command_graph_contraction_hint_t hints = 0>
    inline command_graph_node_t *
    contract(
        command_graph_node_t * u,   /* INOUT */
        command_graph_node_t * v    /* IN */
    ) {
        /* coherence tests */
        assert(u != v);

        /*************************************
         * Reconnect predecessors/successors *
         *************************************/

        /* if u,v are false-twins, the there is nothing to do */
        if constexpr (hints & COMMAND_GRAPH_CONTRACTION_HINT_FALSE_TWINS)
        {
            assert(this->are_false_twins(u, v));

            /* Remove u,v, from predecessors/successosrs lists, and reconnect to w */

            /* if in place, just remove 'v' from predecessors/successors lists, keep 'u', reutrn 'u' */
            if constexpr (hints & COMMAND_GRAPH_CONTRACTION_HINT_INPLACE)
            {
                /* predecessors */
                u->foreach_predecessor([&] (command_graph_node_t * pred) {
                    assert(std::count(pred->successors.begin(), pred->successors.end(), v) == 1);
                    pred->successors.erase(std::find(pred->successors.begin(), pred->successors.end(), v));
                });

                /* successors */
                u->foreach_successor([&] (command_graph_node_t * succ) {
                    assert(std::count(succ->predecessors.begin(), succ->predecessors.end(), v) == 1);
                    succ->predecessors.erase(std::find(succ->predecessors.begin(), succ->predecessors.end(), v));
                });
                return u;
            }
            else
            {
                assert(this->command_graph_node_new);
                command_graph_node_t * w = this->command_graph_node_new(this, CGIR_UNSPECIFIED_DEVICE_UNIQUE_ID, COMMAND_GRAPH_NODE_TYPE_EMPTY);
                assert(w);

                /* predecessors */
                u->foreach_predecessor([&] (command_graph_node_t * pred) {
                    assert(std::count(pred->successors.begin(), pred->successors.end(), u) == 1);
                    assert(std::count(pred->successors.begin(), pred->successors.end(), v) == 1);
                    pred->successors.erase(std::find(pred->successors.begin(), pred->successors.end(), u)); // TODO: 2 loops here, could be optimized
                    pred->successors.erase(std::find(pred->successors.begin(), pred->successors.end(), v));
                    pred->precedes(w);
                });

                /* successors */
                u->foreach_successor([&] (command_graph_node_t * succ) {
                    assert(std::count(succ->predecessors.begin(), succ->predecessors.end(), u) == 1);
                    assert(std::count(succ->predecessors.begin(), succ->predecessors.end(), v) == 1);
                    succ->predecessors.erase(std::find(succ->predecessors.begin(), succ->predecessors.end(), u)); // TODO: 2 loops here, could be optimized
                    succ->predecessors.erase(std::find(succ->predecessors.begin(), succ->predecessors.end(), v));
                    w->precedes(succ);
                });

                return w;
            }
        }
        /* u -> v */
        else if constexpr (hints & COMMAND_GRAPH_CONTRACTION_HINT_U_V_SERIAL)
        {
            assert(this->are_serial(u, v));
            if constexpr (hints & COMMAND_GRAPH_CONTRACTION_HINT_INPLACE)
            {
                /* v successors' predecessors must point to u, not v anymore */
                v->foreach_successor([&] (command_graph_node_t * succ) {
                    assert(std::count(succ->predecessors.begin(), succ->predecessors.end(), v) == 1);
                    assert(succ != u);
                    auto it = std::find(succ->predecessors.begin(), succ->predecessors.end(), v);
                    assert(it != succ->predecessors.end());
                    *it = u;
                });

                /* u successors becomes v successors */
                u->successors = std::move(v->successors);

                return u;
            }
            else
            {
                assert(this->command_graph_node_new);
                command_graph_node_t * w = this->command_graph_node_new(this, CGIR_UNSPECIFIED_DEVICE_UNIQUE_ID, COMMAND_GRAPH_NODE_TYPE_EMPTY);
                assert(w);

                /* predecessors */
                u->foreach_predecessor([&] (command_graph_node_t * pred) {
                    assert(std::count(pred->successors.begin(), pred->successors.end(), u) == 1);
                    pred->successors.erase(std::find(pred->successors.begin(), pred->successors.end(), u));
                    pred->precedes(w);
                });

                /* successors */
                v->foreach_successor([&] (command_graph_node_t * succ) {
                    assert(std::count(succ->predecessors.begin(), succ->predecessors.end(), v) == 1);
                    succ->predecessors.erase(std::find(succ->predecessors.begin(), succ->predecessors.end(), v));
                    w->precedes(succ);
                });

                return w;
            }
        }
        /* v -> u */
        else if constexpr (hints & COMMAND_GRAPH_CONTRACTION_HINT_V_U_SERIAL)
        {
            assert(this->are_serial(v, u));
            if constexpr (hints & COMMAND_GRAPH_CONTRACTION_HINT_INPLACE)
            {
                /* v predecessors' successors must point to u, not v anymore */
                v->foreach_predecessor([&] (command_graph_node_t * pred) {
                    assert(std::count(pred->successors.begin(), pred->successors.end(), v) == 1);
                    assert(pred != u);
                    auto it = std::find(pred->successors.begin(), pred->successors.end(), v);
                    assert(it != pred->successors.end());
                    *it = u;
                });

                /* u successors becomes v successors */
                u->predecessors = std::move(v->predecessors);

                return u;
            }
            else
            {
                assert(this->command_graph_node_new);
                command_graph_node_t * w = this->command_graph_node_new(this, CGIR_UNSPECIFIED_DEVICE_UNIQUE_ID, COMMAND_GRAPH_NODE_TYPE_EMPTY);
                assert(w);

                /* predecessors */
                v->foreach_predecessor([&] (command_graph_node_t * pred) {
                    assert(std::count(pred->successors.begin(), pred->successors.end(), v) == 1);
                    pred->successors.erase(std::find(pred->successors.begin(), pred->successors.end(), v));
                    pred->precedes(w);
                });

                /* successors */
                u->foreach_successor([&] (command_graph_node_t * succ) {
                    assert(std::count(succ->predecessors.begin(), succ->predecessors.end(), u) == 1);
                    succ->predecessors.erase(std::find(succ->predecessors.begin(), succ->predecessors.end(), u));
                    w->precedes(succ);
                });

                return w;
            }
        }
        else // generic case
        {
            abort();
            # if 0
            /*********************************************************************************************/
            /* connect v's predecessors/successors to u, if they are not already predecessors/successors */
            /*********************************************************************************************/

            /* annotate neighbors wih 'u' to avoid setting redundant edges */
            this->foreach_neighbor(u, [&] (command_graph_node_t * neigh) {
                neigh->toto = u;
            });
            u->toto = u;

            /* predecessors */
            this->foreach_predecessor(v, [&] (command_graph_node_t * pred) {
                if (pred->toto == u)
                    continue ;

                /* disconnect from u (careful: we are iterating through v,
                 * therefore only pop from others' lists, not from v. moreover, we
                 * dont really care about these lists in 'v' from now on */

                /* a node should never appear more than once in these lists */
                assert(std::count(pred->successors.begin(), pred->successors.end(), v) <= 1);

                /* remove it if it appears */
                auto it = std::find(pred->successors.begin(), pred->successors.end(), v);
                if (it != pred->successors.end())
                    pred->successors.erase(it);

                /* connect to u */
                pred->precedes(u);
            });

            /* successors */
            this->foreach_successor(v, [&] (command_graph_node_t * succ) {
                if (succ->toto == u)
                    continue ;

                assert(std::count(succ->predecessors.begin(), succ->predecessors.end(), v) <= 1);
                auto it = std::find(succ->predecessors.begin(), succ->predecessors.end(), v);
                if (it != succ->predecessors.end())
                    succ->predecessors.erase(it);

                u->precedes(succ);
            });

            /* Remove edge (u -> v) or (v -> u) */
            # endif

            return u;
        }
    }

    template <command_graph_walk_search_t    search    = COMMAND_GRAPH_WALK_SEARCH_DFS,
              command_graph_walk_order_t     order     = COMMAND_GRAPH_WALK_ORDER_PRE>
    inline void
    walk(
        command_graph_node_t * node,
        std::function<void(command_graph_node_t * node)> f
    ) {
        /* one fresh id per walk, from the process-wide counter: `node` may be
         * shared with another graph, so an id private to this one could alias
         * a stamp that graph already left on it (see command_graph_walk_id_t) */
        node->walk_id = ++command_graph_walk_id_next;
        node->walk<search, order>(f);
    }

    template <command_graph_walk_search_t    search    = COMMAND_GRAPH_WALK_SEARCH_DFS,
              command_graph_walk_order_t     order     = COMMAND_GRAPH_WALK_ORDER_PRE>
    inline void
    walk(std::function<void(command_graph_node_t * node)> f)
    {
        return this->walk<search, order>(this->node_get_entry(), f);
    }

    /* Dump the command graph */
    void dump(FILE * file);
    void dump(const char * fname);

    /**************
     * Iterators *
     *************/

    struct empty_pls_t {};

    template<typename T = empty_pls_t>
    struct node_iterator_t
    {
        /* the node */
        command_graph_node_t * node;

        /* the node local storage */
        T data;

        node_iterator_t(command_graph_node_t * node) : node(node), data() {}
    };

    template <bool include_entry_exit            = false,
              typename T                         = empty_pls_t,
              command_graph_walk_search_t search = COMMAND_GRAPH_WALK_SEARCH_DFS,
              command_graph_walk_order_t  order  = COMMAND_GRAPH_WALK_ORDER_PRE>
    inline std::vector<node_iterator_t<T>>
    create_node_iterators(const command_graph_node_index_t initial_capacity = 2048)
    {
        /* create a vector */
        std::vector<node_iterator_t<T>> vec;
        vec.reserve(initial_capacity);

        /* walk through the graph */
        this->walk<search, order>(
            [&] (command_graph_node_t * node)
            {
                if constexpr (!include_entry_exit)
                {
                    if (node == this->node_get_entry() || node == this->node_get_exit())
                        return ;
                }
                node->iterator_index = vec.size();
                vec.push_back(node);
            }
        );
        return vec;
    }

};

CGIR_NAMESPACE_END

#endif /* __CGIR_COMMAND_GRAPH_HPP__ */
