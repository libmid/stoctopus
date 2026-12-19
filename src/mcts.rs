use crate::game::{Board, GameState, Player};

use deepsize::DeepSizeOf;
use rand::Rng;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

#[derive(DeepSizeOf, Debug)]
pub(crate) struct MCTSArena {
    root_board: Board,
    nodes: Vec<MCTSNode>,
}

#[derive(Copy, Clone, Debug, DeepSizeOf)]
pub struct NodeId(u32);

#[derive(Default, Debug, DeepSizeOf)]
pub struct MCTSNode {
    pub wins: f32,
    pub visits: f32,
    pub parent: Option<NodeId>,
    pub first_child: u32,
    pub num_children: u8,
    pub last_move: Option<u8>,
    pub next_player: Player,
}

impl MCTSNode {
    #[inline]
    pub fn is_expanded(&self) -> bool {
        self.num_children > 0
    }

    #[inline]
    pub fn children(&self) -> impl Iterator<Item = NodeId> {
        (self.first_child..(self.first_child + self.num_children as u32)).map(NodeId)
    }

    #[inline]
    pub(crate) fn children_range(&self) -> std::ops::Range<u32> {
        self.first_child..(self.first_child + self.num_children as u32)
    }
}

enum BestNode {
    Expand(NodeId, Board),
    Terminal(NodeId, GameState),
}

impl MCTSArena {
    pub fn init() -> Self {
        Self::from(Board::default())
    }

    pub fn from(board: Board) -> Self {
        Self {
            root_board: board,
            nodes: vec![MCTSNode {
                wins: 0.0,
                visits: 0.0,
                parent: None,
                first_child: 0,
                num_children: 0,
                last_move: board.last_move,
                next_player: board.next_player,
            }],
        }
    }

    pub fn root(&self) -> NodeId {
        NodeId(0)
    }

    pub(crate) fn board_for(&self, mut id: NodeId) -> Board {
        let mut moves = [0u8; 81];
        let mut len = 0usize;

        while let Some(parent) = self.nodes[id.0 as usize].parent {
            moves[len] = self.nodes[id.0 as usize]
                .last_move
                .expect("Non-root node must have last_move");
            len += 1;
            id = parent;
        }

        let mut board = self.root_board;
        for i in (0..len).rev() {
            board = board.unchecked_play(moves[i]);
        }
        board
    }

    pub fn compact(&mut self, new_root: NodeId) -> NodeId {
        if new_root.0 == 0 {
            return NodeId(0);
        }

        let new_root_board = self.board_for(new_root);
        let old_root = &self.nodes[new_root.0 as usize];
        let mut new_nodes = vec![MCTSNode {
            wins: old_root.wins,
            visits: old_root.visits,
            parent: None,
            first_child: 0,
            num_children: 0,
            last_move: old_root.last_move,
            next_player: old_root.next_player,
        }];

        let mut queue = std::collections::VecDeque::new();
        if old_root.is_expanded() {
            queue.push_back((new_root, NodeId(0)));
        }

        while let Some((old_id, new_id)) = queue.pop_front() {
            let old_node = &self.nodes[old_id.0 as usize];
            let num_children = old_node.num_children;
            let new_first_child = new_nodes.len() as u32;
            new_nodes.reserve(num_children as usize);

            for old_child_id in old_node.children() {
                let old_child = &self.nodes[old_child_id.0 as usize];
                let new_child_id = NodeId(new_nodes.len() as u32);
                new_nodes.push(MCTSNode {
                    wins: old_child.wins,
                    visits: old_child.visits,
                    parent: Some(new_id),
                    first_child: 0,
                    num_children: 0,
                    last_move: old_child.last_move,
                    next_player: old_child.next_player,
                });
                if old_child.is_expanded() {
                    queue.push_back((old_child_id, new_child_id));
                }
            }

            let new_node = &mut new_nodes[new_id.0 as usize];
            new_node.first_child = new_first_child;
            new_node.num_children = num_children;
        }

        self.root_board = new_root_board;
        self.nodes = new_nodes;
        NodeId(0)
    }

    pub(crate) fn resolve(&self, id: &NodeId) -> &MCTSNode {
        &self.nodes[id.0 as usize]
    }

    fn resolve_mut(&mut self, id: &NodeId) -> &mut MCTSNode {
        &mut self.nodes[id.0 as usize]
    }

    pub fn analyze(&mut self, id: NodeId, n_iters: u32) -> (f32, NodeId) {
        let root_board = self.board_for(id);

        #[cfg(not(target_arch = "wasm32"))]
        {
            let n_threads = rayon::current_num_threads().max(1);

            if n_threads <= 1 || n_iters < n_threads as u32 || root_board.game_over() {
                self.run_iterations(id, root_board, n_iters);
            } else {
                let base = n_iters / n_threads as u32;
                let rem = n_iters % n_threads as u32;

                let (_, worker_stats): ((), Vec<Vec<(f32, f32)>>) = rayon::join(
                    || {
                        self.run_iterations(id, root_board, base + u32::from(rem > 0));
                    },
                    || {
                        (1..n_threads)
                            .into_par_iter()
                            .map(|t| {
                                let iters = base + u32::from((t as u32) < rem);
                                let mut arena = MCTSArena::from(root_board);
                                let root = arena.root();
                                arena.run_iterations(root, root_board, iters);
                                arena
                                    .resolve(&root)
                                    .children()
                                    .map(|c| {
                                        let child = arena.resolve(&c);
                                        (child.wins, child.visits)
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .collect()
                    },
                );

                let root_node = self.resolve(&id);
                let first_child = root_node.first_child as usize;
                let num_children = root_node.num_children as usize;
                let mut added_visits = 0.0f32;
                for stats in worker_stats {
                    debug_assert_eq!(stats.len(), num_children);
                    for (idx, (w, v)) in stats.into_iter().enumerate() {
                        let child = &mut self.nodes[first_child + idx];
                        child.wins += w;
                        child.visits += v;
                        added_visits += v;
                    }
                }
                self.resolve_mut(&id).visits += added_visits;
            }
        }

        #[cfg(target_arch = "wasm32")]
        {
            self.run_iterations(id, root_board, n_iters);
        }

        let best_child_id = self.select_best_child(id);
        let best_child = self.resolve(&best_child_id);
        (best_child.wins / best_child.visits * 100.0, best_child_id)
    }

    fn run_iterations(&mut self, id: NodeId, root_board: Board, mut n_iters: u32) {
        let mut rng = SplitMix64::new(rand::thread_rng().gen());
        while n_iters > 0 {
            match self.select(id, root_board, 2.0f32.sqrt()) {
                BestNode::Expand(to_expand_id, board) => {
                    self.expand(to_expand_id, &board);
                    let expanded_node = self.resolve(&to_expand_id);
                    assert!(
                        expanded_node.is_expanded(),
                        "Non terminal node can't have 0 children"
                    );
                    let children_range = expanded_node.children_range();
                    for i in children_range {
                        let child_id = NodeId(i);
                        let child_move = self
                            .resolve(&child_id)
                            .last_move
                            .expect("Expanded child must have last_move");
                        let result = Self::simulate(board.unchecked_play(child_move), &mut rng);
                        self.backpropagate_one(child_id, result);
                    }
                }
                BestNode::Terminal(terminal_node_id, result) => {
                    self.backpropagate_one(terminal_node_id, result);
                }
            }
            n_iters -= 1;
        }
    }

    fn select_best_child(&self, id: NodeId) -> NodeId {
        let node = self.resolve(&id);
        assert!(node.is_expanded(), "Node is terminal");
        let mut max_visits = -1.0;
        let mut best_child = NodeId(node.first_child);
        for child_id in node.children() {
            let child = self.resolve(&child_id);
            if child.visits > max_visits {
                max_visits = child.visits;
                best_child = child_id;
            }
        }

        best_child
    }

    fn select(&self, mut id: NodeId, mut board: Board, c: f32) -> BestNode {
        loop {
            match board.check_game_state() {
                GameState::InProgress => {}
                terminal => return BestNode::Terminal(id, terminal),
            }

            let node = self.resolve(&id);
            if !node.is_expanded() {
                return BestNode::Expand(id, board);
            }
            let mut max_uct = f32::NEG_INFINITY;
            let mut best_child = NodeId(node.first_child);
            for child_id in node.children() {
                let child = self.resolve(&child_id);
                let uct = if child.visits == 0.0 {
                    f32::INFINITY
                } else {
                    child.wins / child.visits + c * (node.visits.ln() / child.visits).sqrt()
                };
                if uct > max_uct {
                    max_uct = uct;
                    best_child = child_id;
                }
            }
            id = best_child;
            let child_move = self
                .resolve(&id)
                .last_move
                .expect("Child node must have last_move");
            board = board.unchecked_play(child_move);
        }
    }

    fn expand(&mut self, id: NodeId, board: &Board) {
        let mut moves = board.get_moves();

        let first_child = self.nodes.len() as u32;
        let num_children = moves.count_ones() as u8;
        self.nodes.reserve(num_children as usize);
        let next_player = board.next_player.other();

        while moves != 0 {
            let i = moves.trailing_zeros() as u8;
            moves &= moves - 1;

            let child_node = MCTSNode {
                wins: 0.0,
                visits: 0.0,
                parent: Some(id),
                first_child: 0,
                num_children: 0,
                last_move: Some(Board::move_from_index(i)),
                next_player,
            };
            self.nodes.push(child_node);
        }
        let node = self.resolve_mut(&id);
        node.first_child = first_child;
        node.num_children = num_children;
    }

    fn simulate(mut board: Board, rng: &mut SplitMix64) -> GameState {
        loop {
            match board.check_game_state() {
                GameState::InProgress => {
                    let moves = board.get_moves();
                    let num_moves = moves.count_ones();

                    let random_move_number = rng.gen_range_u32(num_moves);
                    let move_index =
                        find_kth_high_bit_index(moves, random_move_number).expect("Precalculated");
                    board = board.unchecked_play(Board::move_from_index(move_index));
                }
                terminal => return terminal,
            }
        }
    }

    fn backpropagate_one(&mut self, id: NodeId, result: GameState) {
        match result {
            GameState::InProgress => unreachable!(),
            GameState::Won(winner) => {
                let mut node = self.resolve_mut(&id);
                loop {
                    node.visits += 1.0;
                    if node.next_player.other() == winner {
                        node.wins += 1.0;
                    }
                    if let Some(parent) = node.parent {
                        node = self.resolve_mut(&parent);
                    } else {
                        break;
                    }
                }
            }
            GameState::Draw => {
                let mut node = self.resolve_mut(&id);
                loop {
                    node.wins += 0.5;
                    node.visits += 1.0;
                    if let Some(parent) = node.parent {
                        node = self.resolve_mut(&parent);
                    } else {
                        break;
                    }
                }
            }
        }
    }
}

fn find_kth_high_bit_index(mut n: u128, mut k: u32) -> Option<u8> {
    while n != 0 {
        if k == 0 {
            return Some(n.trailing_zeros() as u8);
        }
        n &= n - 1;
        k -= 1;
    }

    None
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn gen_range_u32(&mut self, upper: u32) -> u32 {
        (((self.next_u64() >> 32) * (upper as u64)) >> 32) as u32
    }
}
