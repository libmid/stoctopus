use wasm_bindgen::prelude::*;

use crate::game::{GameState, Player};
use crate::Engine;

#[wasm_bindgen(js_name = Evaluation)]
#[derive(Clone, Copy, Debug)]
pub struct WasmEvaluation {
    pub confidence: f32,
    pub x_confidence: f32,
    pub o_confidence: f32,
    pub global: u8,
    pub local: u8,
}

#[wasm_bindgen(js_name = Engine)]
pub struct WasmEngine {
    inner: Engine,
}

#[wasm_bindgen(js_class = Engine)]
impl WasmEngine {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: Engine::init(),
        }
    }

    pub fn reset(&mut self) {
        self.inner = Engine::init();
    }

    pub fn play(&mut self, global: u8, local: u8) -> Result<(), JsValue> {
        self.inner
            .play((global, local))
            .map_err(|e| JsValue::from_str(&e.to_string()))
    }

    pub fn play_moves(&mut self, moves: &[u8]) -> Result<(), JsValue> {
        if moves.len() % 2 != 0 {
            return Err(JsValue::from_str(
                "moves must contain an even number of [global, local] bytes",
            ));
        }
        for pair in moves.chunks_exact(2) {
            self.play(pair[0], pair[1])?;
        }
        Ok(())
    }

    pub fn analyze(&mut self, n_iters: u32) -> Result<WasmEvaluation, JsValue> {
        if self.inner.is_game_over() {
            return Err(JsValue::from_str("Game is already over"));
        }
        if n_iters == 0 && !self.inner.resolve_node(&self.inner.current_node).is_expanded() {
            return Err(JsValue::from_str(
                "n_iters must be greater than 0 for an unexpanded position",
            ));
        }

        let ev = self.inner.analyze(n_iters);
        let best_node = self.inner.resolve_node(&ev.best_move);
        let m = best_node
            .last_move
            .ok_or_else(|| JsValue::from_str("Missing move on evaluated node"))?;
        let global = (m >> 4) & 0b1111;
        let local = m & 0b1111;
        let confidence = ev.confidence.clamp(0.0, 100.0);
        let (x_confidence, o_confidence) = match best_node.next_player {
            Player::O => (confidence, 100.0 - confidence),
            Player::X => (100.0 - confidence, confidence),
        };

        Ok(WasmEvaluation {
            confidence,
            x_confidence,
            o_confidence,
            global,
            local,
        })
    }

    pub fn analyze_and_play(&mut self, n_iters: u32) -> Result<WasmEvaluation, JsValue> {
        let eval = self.analyze(n_iters)?;
        self.play(eval.global, eval.local)?;
        Ok(eval)
    }

    pub fn is_game_over(&self) -> bool {
        self.inner.is_game_over()
    }

    pub fn game_state(&self) -> String {
        match self.inner.game_state() {
            GameState::InProgress => "in_progress".to_string(),
            GameState::Won(Player::X) => "x_won".to_string(),
            GameState::Won(Player::O) => "o_won".to_string(),
            GameState::Draw => "draw".to_string(),
        }
    }

    pub fn next_player(&self) -> String {
        match self.inner.resolve_node(&self.inner.current_node).next_player {
            Player::X => "X".to_string(),
            Player::O => "O".to_string(),
        }
    }

    pub fn legal_moves(&self) -> Vec<u8> {
        if self.inner.is_game_over() {
            return Vec::new();
        }
        let mut moves = self
            .inner
            .arena
            .board_for(self.inner.current_node)
            .get_moves();
        let mut out = Vec::with_capacity((moves.count_ones() * 2) as usize);
        while moves != 0 {
            let idx = moves.trailing_zeros() as u8;
            moves &= moves - 1;
            out.push(idx / 9);
            out.push(idx % 9);
        }
        out
    }

    pub fn board(&self) -> Vec<u8> {
        let board = self.inner.arena.board_for(self.inner.current_node);
        let mut out = vec![0u8; 81];
        for idx in 0..81u8 {
            let mask = 1u128 << idx;
            if board.x & mask != 0 {
                out[idx as usize] = 1;
            } else if board.o & mask != 0 {
                out[idx as usize] = 2;
            }
        }
        out
    }

    pub fn meta_board(&self) -> Vec<u8> {
        let board = self.inner.arena.board_for(self.inner.current_node);
        let mut out = vec![0u8; 9];
        for g in 0..9u8 {
            let bit = 1u16 << g;
            let x = (board.gx & bit) != 0;
            let o = (board.go & bit) != 0;
            out[g as usize] = match (x, o) {
                (true, true) => 3,
                (true, false) => 1,
                (false, true) => 2,
                (false, false) => 0,
            };
        }
        out
    }

    pub fn memory(&self) -> usize {
        self.inner.memory()
    }
}
