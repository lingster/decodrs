//! The xorshift generator of the Inkling and Qwen3.8 attention tests.

pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn normals(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| ((0..6).map(|_| (self.next() % 2001) as f32 / 1000.0 - 1.0).sum::<f32>()) * scale * 0.7).collect()
    }
    pub fn around_one(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| 0.5 + (self.next() % 1001) as f32 / 1000.0).collect()
    }
}
