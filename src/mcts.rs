use crate::game::{Board, GameState};

use deepsize::DeepSizeOf;
use rand::Rng;
use rayon::prelude::*;

#[derive(DeepSizeOf, Debug)]
pub(crate) struct MCTSArena {
    nodes: Vec<MCTSNode>,
}

#[derive(Copy, Clone, Debug, DeepSizeOf)]
pub struct NodeId(usize);

#[derive(Default, Debug, DeepSizeOf)]
pub struct MCTSNode {
    pub board: Board,
    pub wins: f32,
    pub visits: f32,
    // Node specific
    pub parent: Option<NodeId>,
    pub children: Option<Vec<NodeId>>,
}

enum BestNode {
    Expand(NodeId),
    NodeId(NodeId),
}

impl MCTSArena {
    pub fn init() -> Self {
        Self {
            nodes: vec![MCTSNode::default()],
        }
    }

    pub fn from(board: Board) -> Self {
        Self {
            nodes: vec![MCTSNode {
                board: board,
                wins: 0.0,
                visits: 0.0,
                parent: None,
                children: None,
            }],
        }
    }

    pub fn root(&self) -> NodeId {
        NodeId(0)
    }

    pub(crate) fn resolve(&self, id: &NodeId) -> &MCTSNode {
        &self.nodes[id.0]
    }

    fn resolve_mut(&mut self, id: &NodeId) -> &mut MCTSNode {
        &mut self.nodes[id.0]
    }

    pub fn analyze(&mut self, id: NodeId, mut n_iters: u32) -> (f32, NodeId) {
        let mut simulation_results = Vec::new();
        while n_iters > 0 {
            match self.select(id, 2.0f32.sqrt()) {
                BestNode::Expand(to_expand_id) => {
                    self.expand(to_expand_id);
                    let expanded_node = self.resolve(&to_expand_id);
                    // The vector is cleared before collecting
                    expanded_node
                        .children
                        .as_ref()
                        .expect("Non terminal node can't have 0 children")
                        .par_iter()
                        .map(|child_id| (*child_id, self.simulate(child_id)))
                        .collect_into_vec(&mut simulation_results);
                }
                BestNode::NodeId(terminal_node_id) => {
                    let terminal_node = self.resolve(&terminal_node_id);
                    let result = terminal_node.board.check_game_state();
                    simulation_results.clear();
                    simulation_results.push((terminal_node_id, result));
                }
            }
            self.backpropagate(&simulation_results);
            n_iters -= 1;
        }

        let best_child_id = self.select_best_child(id);
        let best_child = self.resolve(&best_child_id);
        (best_child.wins / best_child.visits * 100.0, best_child_id)
    }

    fn select_best_child(&self, mut id: NodeId) -> NodeId {
        let node = self.resolve(&id);
        let children = node.children.as_ref().expect("Node is terminal");
        let mut max_uct = 0.0;
        let mut max_uct_index = 0;
        for i in 0..children.len() {
            let child = self.resolve(&children[i]);
            let uct = child.visits;
            if uct > max_uct {
                max_uct = uct;
                max_uct_index = i;
            }
            id = children[max_uct_index];
        }

        id
    }

    fn select(&self, mut id: NodeId, c: f32) -> BestNode {
        let mut node = self.resolve(&id);
        while !node.board.game_over() {
            match &node.children {
                None => {
                    return BestNode::Expand(id);
                }
                Some(children) => {
                    let mut max_uct = 0.0;
                    let mut max_uct_index = 0;
                    for i in 0..children.len() {
                        let child = self.resolve(&children[i]);
                        let uct = child.wins / child.visits
                            + c * (node.visits.ln() / child.visits).sqrt();
                        if uct > max_uct {
                            max_uct = uct;
                            max_uct_index = i;
                        }
                        id = children[max_uct_index];
                    }
                    node = self.resolve(&id);
                }
            }
        }
        BestNode::NodeId(id)
    }

    fn expand(&mut self, id: NodeId) {
        let board = self.resolve(&id).board;
        let mut moves = board.get_moves();

        let mut children = Vec::with_capacity(moves.count_ones() as usize);
        while moves != 0 {
            let i = moves.trailing_zeros() as u8;
            moves &= moves - 1;

            let child_board = board.unchecked_play(Board::move_from_index(i));
            let child_node = MCTSNode {
                board: child_board,
                wins: 0.0,
                visits: 0.0,
                parent: Some(id),
                children: None,
            };
            self.nodes.push(child_node);
            children.push(NodeId(self.nodes.len() - 1));
        }
        let node = self.resolve_mut(&id);
        node.children = Some(children);
    }

    fn simulate(&self, id: &NodeId) -> GameState {
        let node = self.resolve(id);

        let mut board = node.board.clone();
        let mut rng = SplitMix64::new(rand::thread_rng().gen());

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

    fn backpropagate(&mut self, simulation_results: &[(NodeId, GameState)]) {
        for (id, result) in simulation_results {
            match result {
                GameState::InProgress => unreachable!(),
                GameState::Won(winner) => {
                    let mut node = self.resolve_mut(id);
                    loop {
                        node.visits += 1.0;
                        if node.board.next_player.other() == *winner {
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
                    let mut node = self.resolve_mut(id);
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
