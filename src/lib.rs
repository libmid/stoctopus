use std::fmt::{Display, Write as _};
use std::io::{self, Write as _};

use deepsize::DeepSizeOf;
pub use game::{Board, GameState, Player};
pub use mcts::{MCTSNode, NodeId};
use mcts::MCTSArena;

mod game;
mod mcts;
#[cfg(target_arch = "wasm32")]
mod wasm;

pub struct Engine {
    arena: mcts::MCTSArena,
    current_node: NodeId,
}

#[derive(Debug)]
pub struct Evaluation {
    pub confidence: f32,
    pub best_move: NodeId,
}

#[derive(Debug)]
pub enum Error {
    IllegalMove,
}

impl Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::IllegalMove => f.write_str("Illegal move"),
        }
    }
}

impl std::error::Error for Error {}

impl Engine {
    pub fn init() -> Self {
        let arena = MCTSArena::init();

        Self {
            current_node: arena.root(),
            arena,
        }
    }

    pub fn analyze(&mut self, n_iters: u32) -> Evaluation {
        self.current_node = self.arena.compact(self.current_node);
        let (confidence, best_node) = self.arena.analyze(self.current_node, n_iters);

        return Evaluation {
            confidence,
            best_move: best_node,
        };
    }

    pub fn step(&mut self, r#move: NodeId) {
        self.current_node = r#move;
    }

    pub fn play(&mut self, mve: (u8, u8)) -> Result<(), Error> {
        if mve.0 >= 9 || mve.1 >= 9 {
            return Err(Error::IllegalMove);
        }

        let board = self.arena.board_for(self.current_node);
        if board.game_over() {
            return Err(Error::IllegalMove);
        }

        let move_index = mve.0 * 9 + mve.1;
        if (board.get_moves() & (1u128 << move_index)) == 0 {
            return Err(Error::IllegalMove);
        }

        let encoded = Board::move_from_gl(mve.0, mve.1);
        let node = self.arena.resolve(&self.current_node);
        if node.is_expanded() {
            for child in node.children() {
                let child_node = self.arena.resolve(&child);
                if child_node.last_move == Some(encoded) {
                    self.step(child);
                    return Ok(());
                }
            }
            return Err(Error::IllegalMove);
        }

        self.arena = MCTSArena::from(board.unchecked_play(encoded));
        self.current_node = self.arena.root();
        Ok(())
    }

    pub fn print_board(&self) {
        let node = self.arena.resolve(&self.current_node);
        let board = self.arena.board_for(self.current_node);

        let mut out = String::from("\x1b[2J\x1b[H");
        for meta_row in 0..3 {
            if meta_row > 0 {
                out.push_str("---------+---------+---------\n");
            }
            for sub_row in 0..3 {
                for meta_col in 0..3 {
                    if meta_col > 0 {
                        out.push('|');
                    }
                    let global = meta_row * 3 + meta_col;
                    for sub_col in 0..3 {
                        let bit = 1u128 << (global * 9 + sub_row * 3 + sub_col);
                        if board.x & bit != 0 {
                            out.push_str(" X ");
                        } else if board.o & bit != 0 {
                            out.push_str(" O ");
                        } else {
                            out.push_str("   ");
                        }
                    }
                }
                out.push('\n');
            }
        }

        let (x_conf, o_conf) = if node.visits > 0.0 {
            let mover_conf = (node.wins / node.visits * 100.0).clamp(0.0, 100.0);
            match board.next_player {
                Player::O => (mover_conf, 100.0 - mover_conf),
                Player::X => (100.0 - mover_conf, mover_conf),
            }
        } else {
            (50.0, 50.0)
        };

        const BAR_WIDTH: usize = 20;
        let x_blocks = ((x_conf / 100.0) * BAR_WIDTH as f32).round() as usize;
        let o_blocks = BAR_WIDTH.saturating_sub(x_blocks);
        let _ = writeln!(
            out,
            "\nX [{}{}] O  |  X: {:.1}% | O: {:.1}%",
            "█".repeat(x_blocks),
            "░".repeat(o_blocks),
            x_conf,
            o_conf
        );
        if let Some(m) = board.last_move {
            let _ = writeln!(out, "Last move: ({}, {})", (m >> 4) & 0b1111, m & 0b1111);
        }

        print!("{out}");
        let _ = io::stdout().flush();
    }

    pub fn is_game_over(&self) -> bool {
        self.arena.board_for(self.current_node).game_over()
    }
    pub fn game_state(&self) -> GameState {
        self.arena.board_for(self.current_node).check_game_state()
    }

    pub fn memory(&self) -> usize {
        self.arena.deep_size_of()
    }

    pub fn resolve_node(&self, id: &NodeId) -> &MCTSNode {
        self.arena.resolve(id)
    }
}

#[cfg(test)]
mod engine_tests {
    use crate::Engine;

    #[test]
    fn test_engine() {
        let mut engine = Engine::init();
        let mut move_count = 0;
        engine.print_board();
        while !engine.is_game_over() {
            move_count += 1;
            let ev = engine.analyze(1000000);
            engine.step(ev.best_move);
            engine.print_board();
        }

        println!(
            "Result: {:?}; Move Count: {move_count}",
            engine.game_state()
        );
    }

    // #[test]
    fn test_play() {
        let mut engine = Engine::init();
        engine.play((4, 4)).unwrap();
        engine.play((4, 0)).unwrap();
        println!(
            "{:?} \nMemory: {}mb",
            engine.analyze(1000),
            engine.memory() as f32 / 1000.0 / 1000.0
        );
    }
}
