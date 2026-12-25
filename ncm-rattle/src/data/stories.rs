//! A synthetic "tiny stories" language with long-range structure, standing in
//! for TinyStories / LM1B. Because the grammar is known, every generated
//! sample can be checked *exactly* for validity, alongside the paper's
//! generative-perplexity and unigram-entropy metrics.
//!
//! A story is
//!   once upon a time there was a ADJ KIND named NAME .
//!   then 2–4 body sentences, each one of
//!     (a) PRON liked to VERB in the PLACE .
//!     (b) one day NAME found a ADJ OBJ .           (at most once)
//!     (c) PRON was very EMO .
//!     (d) NAME played with the OBJ all day .       (only after (b), same OBJ)
//!   the end .
//! padded with <pad> to L tokens. Constraints that span the whole sequence:
//! NAME is repeated consistently, KIND and PRON agree with NAME's gender, and
//! (d) must refer to the object introduced in (b).

use crate::rng::Rng;

pub const LEN: usize = 48;

const GIRLS: &[&str] = &["lily", "mia", "sue", "anna", "zoe", "emma"];
const BOYS: &[&str] = &["tom", "ben", "max", "leo", "sam", "jack"];
const GIRL_KIND: &[&str] = &["girl", "princess"];
const BOY_KIND: &[&str] = &["boy", "prince"];
const ADJ: &[&str] = &["little", "happy", "big", "shiny", "small", "red", "kind", "old"];
const VERB: &[&str] = &["play", "run", "sing", "read", "dance", "swim"];
const PLACE: &[&str] = &["park", "garden", "forest", "house", "river", "school"];
const OBJ: &[&str] = &["ball", "box", "hat", "toy", "kite", "book", "cup", "key"];
const EMO: &[&str] = &["happy", "sad", "tired", "brave", "excited", "scared"];
const FIXED: &[&str] = &[
    "<pad>", "once", "upon", "a", "time", "there", "was", "named", ".", "she", "he", "liked", "to", "in", "the", "one",
    "day", "found", "very", "played", "with", "all", "end",
];

fn contains(list: &[&str], w: &str) -> bool {
    list.iter().any(|x| *x == w)
}

pub struct Vocab {
    pub words: Vec<String>,
}

impl Vocab {
    pub fn new() -> Vocab {
        let mut words: Vec<String> = Vec::new();
        for list in [FIXED, GIRLS, BOYS, GIRL_KIND, BOY_KIND, ADJ, VERB, PLACE, OBJ, EMO] {
            for w in list.iter() {
                if !words.iter().any(|x| x == w) {
                    words.push(w.to_string());
                }
            }
        }
        Vocab { words }
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    fn id(&self, w: &str) -> u32 {
        match self.words.iter().position(|x| x == w) {
            Some(i) => i as u32,
            None => panic!("unknown word {w}"),
        }
    }

    pub fn encode(&self, words: &[&str]) -> Vec<u32> {
        let mut v: Vec<u32> = words.iter().map(|w| self.id(w)).collect();
        v.resize(LEN, 0);
        v
    }

    pub fn word(&self, id: u32) -> &str {
        match self.words.get(id as usize) {
            Some(w) => w.as_str(),
            None => "?",
        }
    }

    pub fn words_of(&self, ids: &[u32]) -> Vec<&str> {
        ids.iter().map(|&i| self.word(i)).collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let ws: Vec<&str> = ids.iter().map(|&i| self.word(i)).filter(|w| *w != "<pad>").collect();
        ws.join(" ")
    }
}

pub fn sample_story(rng: &mut Rng) -> Vec<&'static str> {
    let girl = rng.bool(0.5);
    let name = *rng.choose(if girl { GIRLS } else { BOYS });
    let kind = *rng.choose(if girl { GIRL_KIND } else { BOY_KIND });
    let pron = if girl { "she" } else { "he" };
    let adj = *rng.choose(ADJ);
    let mut s: Vec<&'static str> = vec!["once", "upon", "a", "time", "there", "was", "a", adj, kind, "named", name, "."];
    let n_body = rng.range_incl(2, 4);
    let mut obj: Option<&'static str> = None;
    for _ in 0..n_body {
        let mut choices = vec!['a', 'c'];
        if obj.is_none() {
            choices.push('b');
            choices.push('b');
        } else {
            choices.push('d');
            choices.push('d');
        }
        match *rng.choose(&choices) {
            'a' => {
                let v = *rng.choose(VERB);
                let p = *rng.choose(PLACE);
                s.extend_from_slice(&[pron, "liked", "to", v, "in", "the", p, "."]);
            }
            'b' => {
                let a = *rng.choose(ADJ);
                let o = *rng.choose(OBJ);
                obj = Some(o);
                s.extend_from_slice(&["one", "day", name, "found", "a", a, o, "."]);
            }
            'c' => {
                let e = *rng.choose(EMO);
                s.extend_from_slice(&[pron, "was", "very", e, "."]);
            }
            _ => {
                let o = match obj {
                    Some(o) => o,
                    None => unreachable!(),
                };
                s.extend_from_slice(&[name, "played", "with", "the", o, "all", "day", "."]);
            }
        }
    }
    s.extend_from_slice(&["the", "end", "."]);
    s
}

/// A cursor over the non-pad words of a sample.
struct Words<'a> {
    w: Vec<&'a str>,
    i: usize,
}

impl<'a> Words<'a> {
    fn next(&mut self) -> Option<&'a str> {
        if self.i < self.w.len() {
            self.i += 1;
            Some(self.w[self.i - 1])
        } else {
            None
        }
    }

    fn expect(&mut self, lit: &str) -> bool {
        self.next() == Some(lit)
    }

    fn next_in(&mut self, list: &[&str]) -> bool {
        match self.next() {
            Some(x) => contains(list, x),
            None => false,
        }
    }
}

/// Exact validity check of a decoded sample against the grammar.
pub fn is_valid(words: &[&str]) -> bool {
    // Padding may only appear at the end.
    if let Some(first_pad) = words.iter().position(|&x| x == "<pad>") {
        if words[first_pad..].iter().any(|&x| x != "<pad>") {
            return false;
        }
    }
    let mut w = Words { w: words.iter().copied().filter(|&x| x != "<pad>").collect(), i: 0 };
    for lit in ["once", "upon", "a", "time", "there", "was", "a"] {
        if !w.expect(lit) {
            return false;
        }
    }
    if !w.next_in(ADJ) {
        return false;
    }
    let girl = match w.next() {
        Some(k) if contains(GIRL_KIND, k) => true,
        Some(k) if contains(BOY_KIND, k) => false,
        _ => return false,
    };
    if !w.expect("named") {
        return false;
    }
    let name = match w.next() {
        Some(n) if (girl && contains(GIRLS, n)) || (!girl && contains(BOYS, n)) => n,
        _ => return false,
    };
    if !w.expect(".") {
        return false;
    }
    let pron = if girl { "she" } else { "he" };
    let mut obj: Option<&str> = None;
    let mut body = 0;
    loop {
        let first = match w.next() {
            Some(f) => f,
            None => return false,
        };
        if first == "the" {
            return body >= 2 && body <= 4 && w.expect("end") && w.expect(".") && w.next().is_none();
        }
        body += 1;
        let ok = if first == pron {
            match w.next() {
                Some("liked") => w.expect("to") && w.next_in(VERB) && w.expect("in") && w.expect("the") && w.next_in(PLACE),
                Some("was") => w.expect("very") && w.next_in(EMO),
                _ => false,
            }
        } else if first == "one" {
            let ok = obj.is_none() && w.expect("day") && w.expect(name) && w.expect("found") && w.expect("a") && w.next_in(ADJ);
            let o = w.next();
            obj = o;
            ok && match o {
                Some(o) => contains(OBJ, o),
                None => false,
            }
        } else if first == name {
            obj.is_some()
                && w.expect("played")
                && w.expect("with")
                && w.expect("the")
                && w.next() == obj
                && w.expect("all")
                && w.expect("day")
        } else {
            false
        };
        if !ok || !w.expect(".") {
            return false;
        }
    }
}

/// Graded validity: the fraction of sentences that are well formed *and*
/// consistent with the story (hero's name and gender from the intro, the
/// object introduced by "found"). Padding and the final "the end ." count
/// like any other sentence. Returns (valid sentences, total sentences).
pub fn sentence_validity(words: &[&str]) -> (usize, usize) {
    let words: Vec<&str> = words.iter().copied().filter(|&w| w != "<pad>").collect();
    let mut sentences: Vec<&[&str]> = Vec::new();
    let mut start = 0;
    for (i, &w) in words.iter().enumerate() {
        if w == "." {
            sentences.push(&words[start..i + 1]);
            start = i + 1;
        }
    }
    if start < words.len() {
        sentences.push(&words[start..]);
    }
    let mut hero: Option<(&str, bool)> = None;
    let mut obj: Option<&str> = None;
    let mut ok = 0;
    let count = sentences.len();
    for (i, s) in sentences.iter().enumerate() {
        let pron_ok = |p: &str, hero: Option<(&str, bool)>| match hero {
            Some((_, g)) => p == if g { "she" } else { "he" },
            None => false,
        };
        let hero_is = |n: &str, hero: Option<(&str, bool)>| match hero {
            Some((h, _)) => h == n,
            None => false,
        };
        let intro = ["once", "upon", "a", "time", "there", "was", "a"];
        let valid = if s.len() == 12 && i == 0 && (0..7).all(|j| s[j] == intro[j]) && s[9] == "named" && s[11] == "." {
            let (adj, kind, name) = (s[7], s[8], s[10]);
            let girl = contains(GIRL_KIND, kind);
            let good = contains(ADJ, adj)
                && (girl || contains(BOY_KIND, kind))
                && if girl { contains(GIRLS, name) } else { contains(BOYS, name) };
            if good {
                hero = Some((name, girl));
            }
            good
        } else if s.len() == 8 && s[1] == "liked" && s[2] == "to" && s[4] == "in" && s[5] == "the" && s[7] == "." {
            pron_ok(s[0], hero) && contains(VERB, s[3]) && contains(PLACE, s[6])
        } else if s.len() == 5 && s[1] == "was" && s[2] == "very" && s[4] == "." {
            pron_ok(s[0], hero) && contains(EMO, s[3])
        } else if s.len() == 8 && s[0] == "one" && s[1] == "day" && s[3] == "found" && s[4] == "a" && s[7] == "." {
            let good = obj.is_none() && hero_is(s[2], hero) && contains(ADJ, s[5]) && contains(OBJ, s[6]);
            if good {
                obj = Some(s[6]);
            }
            good
        } else if s.len() == 8 && s[1] == "played" && s[2] == "with" && s[3] == "the" && s[5] == "all" && s[6] == "day" && s[7] == "." {
            hero_is(s[0], hero) && obj == Some(s[4])
        } else if s.len() == 3 && s[0] == "the" && s[1] == "end" && s[2] == "." {
            i + 1 == count
        } else {
            false
        };
        if valid {
            ok += 1;
        }
    }
    (ok, count)
}

pub fn dataset(n: usize, vocab: &Vocab, rng: &mut Rng) -> Vec<Vec<u32>> {
    (0..n).map(|_| vocab.encode(&sample_story(rng))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_stories_are_valid_and_corruptions_are_not() {
        let mut rng = Rng::new(1);
        let vocab = Vocab::new();
        assert_eq!(vocab.len(), 72);
        for _ in 0..500 {
            let s = sample_story(&mut rng);
            assert!(s.len() <= LEN);
            assert!(is_valid(&s), "{s:?}");
            let ids = vocab.encode(&s);
            let back = vocab.words_of(&ids);
            assert!(is_valid(&back));
            let (ok, n) = sentence_validity(&back);
            assert_eq!(ok, n, "{back:?}");
        }
        let mut s = sample_story(&mut rng);
        let i = s.iter().position(|w| *w == "named").unwrap() + 1;
        s[i] = if contains(GIRLS, s[i]) { "tom" } else { "lily" };
        assert!(!is_valid(&s), "gender mismatch must be rejected");
        let (ok, n) = sentence_validity(&s);
        // The intro is invalid, so every sentence about the hero fails; only "the end ." survives.
        assert_eq!((ok, n), (1, n));
    }
}
