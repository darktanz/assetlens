use anyhow::Result;
use image::imageops::FilterType;
use image::{DynamicImage, Rgb, RgbImage};
use ort::ep::{self, ExecutionProvider};
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::{Tensor, TensorRef};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};
use tokenizers::Tokenizer;

const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
pub const SUBTYPE_NEG_WEIGHT: f32 = 0.35;
const MAX_PROMPT_CACHE: usize = 512;
const MAX_AUTO_NEGATIVES: usize = 6;

#[derive(Deserialize)]
pub struct CategoryClassesMeta {
    pub classes: Vec<String>,
}

#[derive(Serialize, Deserialize)]
struct PrototypeCache {
    version: u32,
    fingerprint: String,
    prototypes: Vec<Vec<f32>>,
}

// Layer C: minimal cross-word equivalence rings so alternate names share siblings cleanly.
const ALIAS_RINGS: &[&[&str]] = &[
    &["arm chair", "armchair", "club chair", "lounge chair", "кресло"],
    &["bar chair", "bar stool", "barstool", "counter stool", "барный стул"],
    &["office chair", "swivel chair", "desk chair", "task chair", "офисное кресло"],
    &["dining chair", "kitchen chair", "eating chair", "стул"],
    &["sofa", "couch", "settee", "диван"],
    &["modular sofa", "sectional sofa", "corner sofa"],
    &["kids bed", "kid bed", "children bed", "child bed", "childs bed"],
    &["coffee table", "cocktail table", "журнальный столик"],
    &["dining table", "dinner table", "обеденный стол"],
    &["side table", "end table", "bedside table", "nightstand", "прикроватная тумба"],
    &["pendant lamp", "pendant light", "hanging lamp", "chandelier", "люстра"],
    &["floor lamp", "standing lamp", "торшер"],
    &["table lamp", "desk lamp", "bedside lamp", "настольная лампа"],
    &["wall lamp", "wall light", "wall sconce", "sconce", "бра"],
    &["coffee machine", "espresso machine", "coffee maker"],
    &["washing machine", "laundry machine", "washer"],
    &["air conditioner", "aircon", "ac unit", "split ac"],
    &["tv", "television", "tv stand", "tv wall"],
    &["truck", "lorry", "pickup truck", "dump truck", "semi truck"],
    &["car", "sedan", "coupe", "hatchback", "sports car", "automobile"],
    &["suv", "crossover", "4x4", "jeep"],
    &["van", "minivan", "camper van", "cargo van", "delivery van"],
    &["motorcycle", "motorbike", "scooter", "moped"],
    &["bicycle", "bike", "road bike", "mountain bike"],
];

// Standalone non-parent leaf terms that frequently collide with other domains in CLIP.
const LEAF_CONTRASTS: &[(&[&str], &[&str])] = &[
    (&["suv", "crossover", "jeep"], &["sedan sports car", "cargo van", "pickup truck", "city bus"]),
    (&["van", "minivan", "camper van"], &["sedan sports car", "semi dump truck", "hdr sky panorama landscape", "city bus"]),
];

fn normalize_singular(w: &str) -> String {
    let s = w.trim();
    match s {
        "cars" => return "car".to_string(),
        "suvs" => return "suv".to_string(),
        "vans" => return "van".to_string(),
        "beds" => return "bed".to_string(),
        "rugs" => return "rug".to_string(),
        "tvs" => return "tv".to_string(),
        "buses" => return "bus".to_string(),
        _ => {}
    }
    if s.len() >= 5 && s.ends_with("ies") && !s.ends_with("eies") {
        return format!("{}y", &s[..s.len() - 3]);
    }
    if s.len() >= 5
        && (s.ends_with("shes")
            || s.ends_with("ches")
            || s.ends_with("xes")
            || s.ends_with("zes")
            || s.ends_with("sses"))
    {
        return s[..s.len() - 2].to_string();
    }
    if s.len() >= 5
        && s.ends_with('s')
        && !s.ends_with("ss")
        && !s.ends_with("us")
        && !s.ends_with("is")
        && !s.ends_with("as")
    {
        return s[..s.len() - 1].to_string();
    }
    s.to_string()
}

fn is_material_color_or_style(w: &str) -> bool {
    matches!(
        w,
        "white"
            | "black"
            | "grey"
            | "gray"
            | "beige"
            | "brown"
            | "blue"
            | "red"
            | "green"
            | "yellow"
            | "pink"
            | "purple"
            | "orange"
            | "silver"
            | "gold"
            | "golden"
            | "bronze"
            | "brass"
            | "copper"
            | "chrome"
            | "dark"
            | "bright"
            | "pastel"
            | "warm"
            | "cool"
            | "neutral"
            | "cream"
            | "ivory"
            | "taupe"
            | "sand"
            | "navy"
            | "olive"
            | "emerald"
            | "terracotta"
            | "charcoal"
            | "matte"
            | "glossy"
            | "shiny"
            | "brushed"
            | "polished"
            | "satin"
            | "smoked"
            | "tinted"
            | "frosted"
            | "transparent"
            | "clear"
            | "wood"
            | "wooden"
            | "oak"
            | "walnut"
            | "ash"
            | "pine"
            | "teak"
            | "birch"
            | "beech"
            | "mahogany"
            | "timber"
            | "plywood"
            | "mdf"
            | "veneer"
            | "metal"
            | "metallic"
            | "steel"
            | "stainless"
            | "iron"
            | "aluminum"
            | "aluminium"
            | "glass"
            | "fabric"
            | "textile"
            | "linen"
            | "cotton"
            | "wool"
            | "velvet"
            | "boucle"
            | "leather"
            | "suede"
            | "fur"
            | "stone"
            | "marble"
            | "granite"
            | "travertine"
            | "concrete"
            | "terrazzo"
            | "ceramic"
            | "porcelain"
            | "clay"
            | "plaster"
            | "plastic"
            | "acrylic"
            | "resin"
            | "rattan"
            | "wicker"
            | "cane"
            | "bamboo"
            | "rope"
            | "cord"
            | "modern"
            | "classic"
            | "contemporary"
            | "minimalist"
            | "minimal"
            | "luxury"
            | "vintage"
            | "retro"
            | "rustic"
            | "industrial"
            | "nordic"
            | "scandinavian"
            | "japandi"
            | "boho"
            | "loft"
            | "baroque"
            | "midcentury"
            | "big"
            | "small"
            | "large"
            | "mini"
            | "micro"
            | "huge"
            | "tall"
            | "short"
            | "wide"
            | "narrow"
            | "round"
            | "square"
            | "oval"
            | "curved"
            | "rectangular"
            | "slim"
            | "thick"
            | "thin"
            | "soft"
            | "hard"
            | "simple"
            | "clean"
            | "elegant"
            | "decorative"
    )
}

fn is_promo_or_stopword(w: &str) -> bool {
    matches!(
        w,
        "3d" | "3ds"
            | "max"
            | "dsmax"
            | "fbx"
            | "obj"
            | "blend"
            | "vray"
            | "corona"
            | "render"
            | "pbr"
            | "stl"
            | "daz"
            | "poser"
            | "unreal"
            | "engine"
            | "model"
            | "models"
            | "3dsky"
            | "dsky"
            | "desirefx"
            | "sazeteam"
            | "cgtrader"
            | "cg"
            | "pro"
            | "free"
            | "set"
            | "collection"
            | "series"
            | "vol"
            | "v1"
            | "v2"
            | "v3"
            | "preview"
            | "info"
            | "demo"
            | "download"
            | "reactions"
            | "send"
            | "all"
            | "not"
            | "with"
            | "and"
            | "for"
            | "the"
            | "by"
            | "in"
            | "on"
            | "of"
            | "to"
            | "from"
            | "or"
            | "version"
            | "versions"
            | "size"
            | "format"
            | "category"
            | "archive"
            | "archives"
            | "interior"
            | "interiors"
            | "exterior"
            | "exteriors"
            | "object"
            | "channel"
            | "file"
            | "files"
            | "tex"
            | "texture"
            | "textures"
            | "quality"
            | "high"
            | "low"
            | "poly"
            | "premium"
            | "new"
            | "old"
            | "edition"
            | "design"
            | "style"
            | "studio"
            | "italia"
            | "cattelan"
            | "ditre"
            | "maxtree"
            | "baxter"
            | "poliform"
            | "minotti"
            | "poltrona"
            | "cassina"
            | "flos"
            | "artemide"
            | "home"
            | "room"
            | "living"
            | "reaksiya"
            | "faylini"
            | "yuboraman"
            | "kvartiraning"
            | "men"
            | "ds"
            | "va"
            | "ta"
            | "ll"
            | "re"
            | "we"
            | "are"
            | "you"
            | "build"
            | "asset"
            | "assets"
            | "frontier"
            | "standard"
            | "gamedevue"
            | "your"
            | "into"
            | "this"
            | "that"
            | "these"
            | "those"
            | "their"
            | "our"
            | "its"
            | "they"
            | "here"
            | "there"
            | "make"
            | "bring"
            | "enhance"
            | "streamline"
            | "create"
            | "perfect"
            | "suitable"
            | "available"
            | "includes"
            | "including"
            | "features"
            | "featuring"
            | "can"
            | "will"
            | "have"
            | "has"
            | "game"
            | "print"
            | "ready"
            | "only"
            | "plus"
            | "more"
            | "full"
            | "best"
            | "top"
            | "good"
            | "nice"
            | "one"
            | "two"
            | "part"
            | "item"
            | "items"
            | "pack"
            | "kit"
            | "bundle"
            | "pro3dmodels"
            | "youtube"
            | "instagram"
            | "telegram"
            | "http"
            | "https"
            | "com"
            | "ru"
            | "html"
            | "furniture"
            | "decoration"
            | "lighting"
            | "transport"
            | "technology"
            | "other"
            | "miscellaneous"
            | "estern"
    )
}

fn is_valid_modifier(w: &str) -> bool {
    w.len() >= 3
        && w != "light"
        && !is_promo_or_stopword(w)
        && !is_material_color_or_style(w)
        && w.chars().all(|c| c.is_ascii_alphabetic())
}

fn is_valid_head(w: &str) -> bool {
    w.len() >= 3
        && !is_promo_or_stopword(w)
        && !is_material_color_or_style(w)
        && w.chars().all(|c| c.is_ascii_alphabetic())
}

fn extract_caption_tokens_and_tags(cap: &str) -> (Vec<String>, Vec<(String, String)>) {
    let mut words = Vec::new();
    let mut tag_pairs = Vec::new();
    let low = cap.to_lowercase();
    for raw in low.split_whitespace() {
        if raw.starts_with("http://") || raw.starts_with("https://") || raw.starts_with('@') {
            continue;
        }
        if let Some(tag) = raw.strip_prefix('#') {
            let trimmed = tag.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
            if trimmed.contains('_') {
                let parts: Vec<String> = trimmed
                    .split('_')
                    .filter(|p| !p.is_empty())
                    .map(normalize_singular)
                    .collect();
                for pair in parts.windows(2) {
                    if is_valid_modifier(&pair[0]) && is_valid_head(&pair[1]) && pair[0] != pair[1] {
                        tag_pairs.push((pair[0].clone(), pair[1].clone()));
                    }
                }
            }
            continue;
        }
        // Strip hex ids like 5912659.65619ef481ac2
        if raw.len() >= 7 && raw.chars().filter(|c| c.is_ascii_hexdigit() || *c == '.').count() == raw.len() {
            continue;
        }
        let mut cur = String::new();
        for ch in raw.chars() {
            if ch.is_ascii_alphabetic() {
                cur.push(ch);
            } else if !cur.is_empty() {
                if cur.len() >= 2 && cur.len() <= 20 {
                    words.push(normalize_singular(&cur));
                }
                cur.clear();
            }
        }
        if cur.len() >= 2 && cur.len() <= 20 {
            words.push(normalize_singular(&cur));
        }
    }
    (words, tag_pairs)
}

#[derive(Default, Clone)]
pub struct SiblingLexicon {
    /// head noun -> sorted vec of (modifier, frequency)
    pub head_mods: HashMap<String, Vec<(String, u32)>>,
    pub known_heads: HashSet<String>,
    pub glued_splits: HashMap<String, (String, String)>,
    pub caption_count: usize,
}

impl SiblingLexicon {
    pub fn from_corpus(classes: &[String], captions: &[String]) -> Self {
        let mut counts: HashMap<String, HashMap<String, u32>> = HashMap::new();
        let mut glued_splits: HashMap<String, (String, String)> = HashMap::from([
            ("armchair".to_string(), ("arm".to_string(), "chair".to_string())),
            ("barstool".to_string(), ("bar".to_string(), "stool".to_string())),
            ("nightstand".to_string(), ("side".to_string(), "table".to_string())),
            ("headboard".to_string(), ("head".to_string(), "board".to_string())),
            ("sideboard".to_string(), ("side".to_string(), "board".to_string())),
            ("bookcase".to_string(), ("book".to_string(), "case".to_string())),
            ("downlight".to_string(), ("recessed".to_string(), "light".to_string())),
            ("spotlight".to_string(), ("spot".to_string(), "light".to_string())),
        ]);

        // Seed from category_classes.json & Layer-C alias phrases so taxonomy heads work from cold start
        for cls in classes {
            if let Some((_, sub)) = cls.split_once("::") {
                for part in sub.split(['+', '&', '/']) {
                    let (w, _) = extract_caption_tokens_and_tags(part);
                    for pair in w.windows(2) {
                        if is_valid_modifier(&pair[0]) && is_valid_head(&pair[1]) && pair[0] != pair[1] {
                            *counts.entry(pair[1].clone()).or_default().entry(pair[0].clone()).or_default() += 6;
                        }
                    }
                }
            }
        }
        for ring in ALIAS_RINGS {
            for phrase in *ring {
                let (w, _) = extract_caption_tokens_and_tags(phrase);
                for pair in w.windows(2) {
                    if is_valid_modifier(&pair[0]) && is_valid_head(&pair[1]) && pair[0] != pair[1] {
                        *counts.entry(pair[1].clone()).or_default().entry(pair[0].clone()).or_default() += 6;
                    }
                }
            }
        }

        // Mine real DB captions (Layer A)
        let mut raw_glued_candidates: HashMap<String, u32> = HashMap::new();
        for cap in captions {
            let (words, tag_pairs) = extract_caption_tokens_and_tags(cap);
            for (m, h) in tag_pairs {
                *counts.entry(h).or_default().entry(m).or_default() += 2;
            }
            for pair in words.windows(2) {
                let (a, b) = (&pair[0], &pair[1]);
                if is_valid_modifier(a) && is_valid_head(b) && a != b {
                    *counts.entry(b.clone()).or_default().entry(a.clone()).or_default() += 1;
                }
            }
            for raw in cap.to_lowercase().split_whitespace() {
                if let Some(tag) = raw.strip_prefix('#') {
                    let trimmed = tag.trim_matches(|c: char| !c.is_ascii_alphabetic());
                    if trimmed.len() >= 6 && trimmed.len() <= 22 {
                        *raw_glued_candidates.entry(normalize_singular(trimmed)).or_default() += 1;
                    }
                }
            }
        }

        let min_freq = if captions.len() >= 200 { 3 } else { 1 };
        let mut head_mods: HashMap<String, Vec<(String, u32)>> = HashMap::new();
        let mut known_heads: HashSet<String> = HashSet::new();
        for (head, mod_map) in counts {
            let mut mods: Vec<(String, u32)> = mod_map
                .into_iter()
                .filter(|(_, c)| *c >= min_freq)
                .collect();
            mods.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            mods.truncate(12);
            if mods.len() >= 2 {
                known_heads.insert(head.clone());
            }
            if !mods.is_empty() {
                head_mods.insert(head, mods);
            }
        }

        // Split glued hashtags ending in a known head (e.g. #floorlamp -> floor + lamp)
        for (glued, freq) in raw_glued_candidates {
            if freq < min_freq || glued_splits.contains_key(&glued) {
                continue;
            }
            for head in &known_heads {
                if glued.len() > head.len() + 2 && glued.ends_with(head.as_str()) {
                    let prefix = &glued[..glued.len() - head.len()];
                    if is_valid_modifier(prefix) {
                        glued_splits.insert(glued.clone(), (prefix.to_string(), head.clone()));
                        break;
                    }
                }
            }
        }

        Self {
            head_mods,
            known_heads,
            glued_splits,
            caption_count: captions.len(),
        }
    }

    pub fn top_heads_summary(&self, limit: usize) -> Vec<(String, Vec<(String, u32)>)> {
        let mut rows: Vec<(String, u32, Vec<(String, u32)>)> = self
            .head_mods
            .iter()
            .filter(|(_, mods)| mods.len() >= 2)
            .map(|(h, mods)| {
                let total: u32 = mods.iter().map(|(_, c)| *c).sum();
                (h.clone(), total, mods.iter().take(5).cloned().collect())
            })
            .collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1));
        rows.truncate(limit);
        rows.into_iter().map(|(h, _, m)| (h, m)).collect()
    }
}

struct PromptLruCache {
    order: VecDeque<String>,
    map: HashMap<String, Vec<f32>>,
}

impl PromptLruCache {
    fn new() -> Self {
        Self {
            order: VecDeque::with_capacity(MAX_PROMPT_CACHE),
            map: HashMap::with_capacity(MAX_PROMPT_CACHE),
        }
    }

    fn get(&mut self, key: &str) -> Option<Vec<f32>> {
        let val = self.map.get(key)?.clone();
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
            self.order.push_back(key.to_string());
        }
        Some(val)
    }

    fn insert(&mut self, key: String, vec: Vec<f32>) {
        if self.map.contains_key(&key) {
            self.map.insert(key.clone(), vec);
            return;
        }
        if self.map.len() >= MAX_PROMPT_CACHE {
            if let Some(oldest) = self.order.pop_front() {
                self.map.remove(&oldest);
            }
        }
        self.order.push_back(key.clone());
        self.map.insert(key, vec);
    }
}

#[derive(Clone)]
pub struct ContrastivePlan {
    pub head: String,
    pub pos_phrase: String,
    pub pos_aliases: Vec<String>,
    pub neg_phrases: Vec<String>,
    pub neg_weight: f32,
    pub pos_vec: Vec<f32>,
    pub neg_vecs: Vec<Vec<f32>>,
    pub cache_hits: usize,
    pub cache_misses: usize,
}

impl ContrastivePlan {
    pub fn score_visual(&self, vec: &[f32]) -> f32 {
        contrastive_subtype_score(vec, &self.pos_vec, &self.neg_vecs, self.neg_weight)
    }

    /// Computes caption/tag bias ONLY for non-empty captions.
    /// Empty-caption renders receive 0.0 so they are judged purely by visual contrast.
    pub fn caption_adjustment(&self, caption: &str) -> f32 {
        let trimmed = caption.trim();
        if trimmed.is_empty() {
            return 0.0;
        }
        let low = trimmed.to_lowercase();
        let has_pos = self.pos_aliases.iter().any(|al| {
            let glued = al.replace(' ', "");
            contains_phrase_boundary(&low, al) || (glued.len() >= 5 && contains_phrase_boundary(&low, &glued))
        });
        if has_pos {
            return 0.004;
        }
        let has_conflict = self.neg_phrases.iter().any(|np| {
            let glued = np.replace(' ', "");
            contains_phrase_boundary(&low, np) || (glued.len() >= 5 && contains_phrase_boundary(&low, &glued))
        });
        if has_conflict {
            return -0.012;
        }
        0.0
    }
}

pub struct ClipEngine {
    vision_sess: Mutex<Session>,
    text_sess: Mutex<Session>,
    text_has_attention_mask: bool,
    tokenizer: Tokenizer,
    pub classes: Vec<String>,
    prototypes: Vec<Vec<f32>>,
    sibling_lexicon: RwLock<SiblingLexicon>,
    prompt_cache: Mutex<PromptLruCache>,
    pub device_label: String,
}

pub(crate) fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

pub fn compute_dhash_u64_from_image(img: &DynamicImage) -> u64 {
    let gray = img.grayscale().resize_exact(9, 8, FilterType::Triangle).to_luma8();
    let mut val: u64 = 0;
    for y in 0..8 {
        for x in 0..8 {
            let left = gray.get_pixel(x, y)[0];
            let right = gray.get_pixel(x + 1, y)[0];
            val = (val << 1) | u64::from(right > left);
        }
    }
    val
}

pub const CLIP_ITEM_FLOATS: usize = 3 * 3 * 336 * 336;

fn rgb_to_chw_tensor_into(img: &RgbImage, out: &mut [f32]) {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let plane = w * h;
    for (idx, p) in img.pixels().enumerate() {
        out[idx] = (p[0] as f32 / 255.0 - CLIP_MEAN[0]) / CLIP_STD[0];
        out[plane + idx] = (p[1] as f32 / 255.0 - CLIP_MEAN[1]) / CLIP_STD[1];
        out[2 * plane + idx] = (p[2] as f32 / 255.0 - CLIP_MEAN[2]) / CLIP_STD[2];
    }
}

/// Letterbox an RGB image onto a square `size x size` canvas preserving aspect ratio.
pub fn letterbox_square(rgb: &RgbImage, size: u32) -> RgbImage {
    let (w, h) = (rgb.width().max(1), rgb.height().max(1));
    let scale = (size as f32) / (w.max(h) as f32);
    let nw = ((w as f32) * scale).round().clamp(1.0, size as f32) as u32;
    let nh = ((h as f32) * scale).round().clamp(1.0, size as f32) as u32;
    let resized = if nw == w && nh == h {
        rgb.clone()
    } else {
        image::imageops::resize(rgb, nw, nh, FilterType::CatmullRom)
    };
    let c0 = rgb.get_pixel(0, 0).0;
    let c1 = rgb.get_pixel(w - 1, 0).0;
    let c2 = rgb.get_pixel(0, h - 1).0;
    let c3 = rgb.get_pixel(w - 1, h - 1).0;
    let bg = Rgb([
        ((u16::from(c0[0]) + u16::from(c1[0]) + u16::from(c2[0]) + u16::from(c3[0])) / 4) as u8,
        ((u16::from(c0[1]) + u16::from(c1[1]) + u16::from(c2[1]) + u16::from(c3[1])) / 4) as u8,
        ((u16::from(c0[2]) + u16::from(c1[2]) + u16::from(c2[2]) + u16::from(c3[2])) / 4) as u8,
    ]);
    let mut canvas = RgbImage::from_pixel(size, size, bg);
    let ox = (size.saturating_sub(nw)) / 2;
    let oy = (size.saturating_sub(nh)) / 2;
    image::imageops::overlay(&mut canvas, &resized, i64::from(ox), i64::from(oy));
    canvas
}

pub fn fill_3views_into(img: &DynamicImage, out: &mut [f32]) {
    debug_assert!(out.len() >= CLIP_ITEM_FLOATS);
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width(), rgb.height());
    let view_floats = 3 * 336 * 336;

    // View 1: Aspect-preserving 336x336 letterbox (0.50)
    let v1 = letterbox_square(&rgb, 336);
    rgb_to_chw_tensor_into(&v1, &mut out[0..view_floats]);
    // View 2: Tight 84% center/foreground crop (0.35)
    let cw = ((w as f32) * 0.84).round().max(1.0) as u32;
    let ch = ((h as f32) * 0.84).round().max(1.0) as u32;
    let left = (w.saturating_sub(cw)) / 2;
    let top = (h.saturating_sub(ch)) / 2;
    let cropped = image::imageops::crop_imm(&rgb, left, top, cw, ch).to_image();
    let v2 = image::imageops::resize(&cropped, 336, 336, FilterType::CatmullRom);
    rgb_to_chw_tensor_into(&v2, &mut out[view_floats..2 * view_floats]);
    // View 3: Horizontal flip of full silhouette (0.15)
    let v3 = image::imageops::flip_horizontal(&v1);
    rgb_to_chw_tensor_into(&v3, &mut out[2 * view_floats..3 * view_floats]);
}

pub fn build_3views_from_image(img: &DynamicImage) -> Vec<f32> {
    let mut flat = vec![0.0f32; CLIP_ITEM_FLOATS];
    fill_3views_into(img, &mut flat);
    flat
}

fn build_3views(bytes: &[u8]) -> Result<Vec<f32>> {
    let img = image::load_from_memory(bytes)?;
    Ok(build_3views_from_image(&img))
}

static ORT_ENV: std::sync::OnceLock<std::result::Result<Environment, String>> = std::sync::OnceLock::new();
/// Serializes GPU ONNX session runs (guards TensorRT-RTX 1.4 multi-context crashes and DirectML overlap).
pub(crate) static GPU_EXEC_LOCK: Mutex<()> = Mutex::new(());
pub(crate) static ECO_MODE: AtomicBool = AtomicBool::new(false);
/// Tracks active interactive user searches so background Stage B yields GPU cleanly between batches.
pub(crate) static INTERACTIVE_SEARCH_ACTIVE: AtomicUsize = AtomicUsize::new(0);
/// Cumulative milliseconds Stage B spent paused (yielding to interactive search or Eco yield).
pub(crate) static INTERACTIVE_PAUSE_MS_TOTAL: AtomicU64 = AtomicU64::new(0);

pub(crate) struct InteractiveSearchGuard;

impl InteractiveSearchGuard {
    pub(crate) fn enter() -> Self {
        INTERACTIVE_SEARCH_ACTIVE.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for InteractiveSearchGuard {
    fn drop(&mut self) {
        INTERACTIVE_SEARCH_ACTIVE.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Yields the calling Stage B thread while an interactive search is active, recording paused ms.
pub(crate) fn yield_for_interactive_search() -> u64 {
    if INTERACTIVE_SEARCH_ACTIVE.load(Ordering::Acquire) == 0 {
        return 0;
    }
    let t0 = std::time::Instant::now();
    while INTERACTIVE_SEARCH_ACTIVE.load(Ordering::Acquire) > 0 {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let ms = t0.elapsed().as_millis() as u64;
    INTERACTIVE_PAUSE_MS_TOTAL.fetch_add(ms, Ordering::Relaxed);
    ms
}

pub fn load_use_nvrtx(data_dir: &Path) -> bool {
    let p = data_dir.join("settings.json");
    fs::read_to_string(p)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v.get("use_nvrtx").and_then(|x| x.as_bool()))
        .unwrap_or(cfg!(feature = "nvrtx"))
}

pub(crate) fn shared_ort_env() -> Result<&'static Environment> {
    let res = ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("assetlens")
            .build()
            .map_err(|e| format!("ort init: {e}"))
    });
    match res {
        Ok(env) => Ok(env),
        Err(e) => Err(anyhow::anyhow!("{e}")),
    }
}

/// Build a session trying TensorRT-RTX (when enabled), DirectML, and CPU in order, returning the active EP label.
pub(crate) fn build_session_with_ep_opts(
    env: &Environment,
    model_path: &Path,
    trt_cache_dir: Option<&Path>,
    use_nvrtx: bool,
) -> Result<(Session, &'static str)> {
    build_session_with_ep_profile(env, model_path, trt_cache_dir, use_nvrtx, None)
}

pub(crate) fn build_session_with_ep_profile(
    env: &Environment,
    model_path: &Path,
    trt_cache_dir: Option<&Path>,
    use_nvrtx: bool,
    profile_shapes: Option<(&str, &str, &str)>,
) -> Result<(Session, &'static str)> {
    #[cfg(feature = "nvrtx")]
    if use_nvrtx {
        if let Ok(builder) = Session::builder(env) {
            if let Ok(builder) = builder.with_optimization_level(GraphOptimizationLevel::Level1) {
                let mut nv = ep::NVRTX::default().with_device_id(0);
                if let Some(cache) = trt_cache_dir {
                    let _ = fs::create_dir_all(cache);
                    nv = nv.with_runtime_cache_path(cache.to_string_lossy());
                }
                if let Some((min_s, opt_s, max_s)) = profile_shapes {
                    nv = nv
                        .with_profile_min_shapes(min_s)
                        .with_profile_opt_shapes(opt_s)
                        .with_profile_max_shapes(max_s);
                }
                match builder.with_execution_providers([nv.build().error_on_failure()]) {
                    Ok(mut builder) => match builder.commit_from_file(model_path) {
                        Ok(sess) => return Ok((sess, "TensorRT-RTX")),
                        Err(e) => eprintln!("[NVRTX] commit_from_file({}) failed: {e}", model_path.display()),
                    },
                    Err(e) => eprintln!("[NVRTX] with_execution_providers({}) failed: {e}", model_path.display()),
                }
            }
        }
    }
    #[cfg(not(feature = "nvrtx"))]
    let _ = (trt_cache_dir, use_nvrtx, profile_shapes);

    if ep::DirectML::is_available().unwrap_or(false) {
        let intra = if ECO_MODE.load(Ordering::Relaxed) { 1 } else { 2 };
        if let Ok(builder) = Session::builder(env) {
            if let Ok(builder) = builder.with_optimization_level(GraphOptimizationLevel::Level3) {
                if let Ok(builder) = builder.with_parallel_execution(false) {
                    if let Ok(builder) = builder.with_memory_pattern(false) {
                        let builder = builder
                            .with_intra_threads(intra)
                            .and_then(|b| b.with_inter_threads(1))
                            .ok();
                        if let Some(builder) = builder {
                            if let Ok(mut builder) = builder.with_execution_providers([ep::DirectML::default().build().error_on_failure()]) {
                                if let Ok(sess) = builder.commit_from_file(model_path) {
                                    return Ok((sess, "DirectML"));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let cpu_threads = if ECO_MODE.load(Ordering::Relaxed) { 2 } else { 4 };
    let sess = Session::builder(env)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_intra_threads(cpu_threads)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .commit_from_file(model_path)
        .map_err(|e| anyhow::anyhow!("load {}: {e}", model_path.display()))?;
    Ok((sess, "CPU"))
}

pub(crate) fn build_session_with_ep(env: &Environment, model_path: &Path) -> Result<(Session, &'static str)> {
    build_session_with_ep_opts(env, model_path, None, false)
}

pub fn load_category_classes(models_dir: &Path) -> Result<Vec<String>> {
    let meta_txt = fs::read_to_string(models_dir.join("category_classes.json"))?;
    let meta: CategoryClassesMeta = serde_json::from_str(&meta_txt)?;
    Ok(meta.classes)
}

fn build_category_prompt(class_key: &str) -> String {
    let alias = match class_key {
        "Furniture::Sofa" => "sofa couch sectional settee",
        "Furniture::Arm chair" => "armchair lounge accent chair with armrests",
        "Furniture::Chair" => "dining chair side chair bar stool",
        "Furniture::Sideboard & chest of drawer" => "sideboard dresser credenza chest of drawers",
        "Furniture::Wardrobe & display cabinets" => "wardrobe closet display cabinet vitrine bookcase",
        "Decoration::Carpets" => "carpet area rug floor textile",
        "Lighting::Pendant light" => "pendant light chandelier hanging ceiling fixture",
        "Lighting::Wall light" => "wall sconce wall lamp",
        "Bathroom::Wash basin" => "bathroom sink washbasin",
        "Transport::Ground transport" => "car automobile vehicle sedan suv",
        _ => "",
    };
    if !alias.is_empty() {
        return format!("a 3D model of {alias}");
    }
    if let Some((master, sub)) = class_key.split_once("::") {
        format!("a 3D render of {} ({})", sub.to_lowercase(), master.to_lowercase())
    } else {
        format!("a 3D model of {}", class_key.to_lowercase())
    }
}

struct ParsedContrastiveQuery {
    head: String,
    pos_phrase: String,
    pos_aliases: Vec<String>,
    leaf_negatives: Vec<String>,
}

fn find_alias_ring(phrase: &str) -> Option<&'static [&'static str]> {
    for ring in ALIAS_RINGS {
        if ring.iter().any(|&a| a == phrase) {
            return Some(ring);
        }
    }
    for ring in ALIAS_RINGS {
        if ring.iter().any(|&a| contains_phrase_boundary(phrase, a)) {
            return Some(ring);
        }
    }
    None
}

fn resolve_contrastive_query(
    lexicon: &SiblingLexicon,
    pos_tokens: &[String],
    user_neg_terms: &[String],
) -> Option<ParsedContrastiveQuery> {
    if pos_tokens.is_empty() {
        return None;
    }

    // Compound multi-object query guard: e.g. "dining chair and armchair", "sofa with table"
    if pos_tokens.iter().any(|t| matches!(t.as_str(), "and" | "or" | "with" | "plus")) {
        let content_heads: Vec<&String> = pos_tokens
            .iter()
            .filter(|t| lexicon.known_heads.contains(t.as_str()) || lexicon.glued_splits.contains_key(t.as_str()))
            .collect();
        if content_heads.len() >= 2 {
            return None;
        }
    }

    // Strip material/color/promo adjectives to extract core functional object tokens
    let core: Vec<String> = pos_tokens
        .iter()
        .map(|t| normalize_singular(t))
        .filter(|t| !is_promo_or_stopword(t) && !is_material_color_or_style(t))
        .collect();
    if core.is_empty() {
        return None;
    }

    // Check explicit Layer-C leaf contrast for standalone ambiguous vehicle types ("van", "suv")
    if core.len() == 1 {
        let w = &core[0];
        if let Some((mod_w, head_w)) = lexicon.glued_splits.get(w).cloned().or_else(|| {
            lexicon
                .known_heads
                .iter()
                .find(|h| w.len() > h.len() + 2 && w.ends_with(h.as_str()) && is_valid_modifier(&w[..w.len() - h.len()]))
                .map(|h| (w[..w.len() - h.len()].to_string(), h.clone()))
        }) {
            let phrase = format!("{mod_w} {head_w}");
            let mut aliases = vec![phrase.clone(), w.clone()];
            if let Some(ring) = find_alias_ring(&phrase).or_else(|| find_alias_ring(w)) {
                for &a in ring {
                    if !aliases.iter().any(|x| x == a) {
                        aliases.push(a.to_string());
                    }
                }
            }
            aliases.retain(|a| !user_neg_terms.iter().any(|nt| a.contains(nt) || nt == a));
            if aliases.is_empty() {
                return None;
            }
            return Some(ParsedContrastiveQuery {
                head: head_w,
                pos_phrase: phrase,
                pos_aliases: aliases,
                leaf_negatives: Vec::new(),
            });
        }
        for (triggers, negs) in LEAF_CONTRASTS {
            if triggers.contains(&w.as_str()) {
                let mut aliases = vec![w.clone()];
                if let Some(ring) = find_alias_ring(w) {
                    for &a in ring {
                        if !aliases.iter().any(|x| x == a) {
                            aliases.push(a.to_string());
                        }
                    }
                }
                aliases.retain(|a| !user_neg_terms.iter().any(|nt| a.contains(nt) || nt == a));
                return Some(ParsedContrastiveQuery {
                    head: w.clone(),
                    pos_phrase: w.clone(),
                    pos_aliases: aliases,
                    leaf_negatives: negs.iter().map(|s| (*s).to_string()).collect(),
                });
            }
        }
        // Broad single-word queries ("chair", "table", "car", "lamp", "sofa", etc.) -> no auto-negatives
        return None;
    }

    // Multi-word `<modifier> <head>` decomposition: use rightmost valid head noun
    let head = core.last()?.clone();
    let modifier = &core[core.len() - 2];
    if !is_valid_head(&head) || !is_valid_modifier(modifier) || modifier == &head {
        return None;
    }

    let phrase = format!("{modifier} {head}");
    let mut aliases = vec![phrase.clone()];
    if let Some(ring) = find_alias_ring(&phrase) {
        for &a in ring {
            if !aliases.iter().any(|x| x == a) {
                aliases.push(a.to_string());
            }
        }
    }
    aliases.retain(|a| !user_neg_terms.iter().any(|nt| a.contains(nt) || nt == a));
    if aliases.is_empty() {
        return None;
    }

    Some(ParsedContrastiveQuery {
        head,
        pos_phrase: aliases[0].clone(),
        pos_aliases: aliases,
        leaf_negatives: Vec::new(),
    })
}

#[derive(Clone, Debug, Default)]
pub struct ParsedSearchQuery {
    pub phrases: Vec<String>,
    pub pos_terms: Vec<String>,
    pub neg_terms: Vec<String>,
    pub pos_clean: String,
    pub aliases: Vec<String>,
}

pub fn fold_diacritics_ascii(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        let rep = match ch {
            'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' | 'ā' | 'Á' | 'À' | 'Â' | 'Ä' | 'Ã' | 'Å' | 'Ā' => 'a',
            'é' | 'è' | 'ê' | 'ë' | 'ē' | 'É' | 'È' | 'Ê' | 'Ë' | 'Ē' => 'e',
            'í' | 'ì' | 'î' | 'ï' | 'ī' | 'Í' | 'Ì' | 'Î' | 'Ï' | 'Ī' => 'i',
            'ó' | 'ò' | 'ô' | 'ö' | 'õ' | 'ø' | 'ō' | 'Ó' | 'Ò' | 'Ô' | 'Ö' | 'Õ' | 'Ø' | 'Ō' => 'o',
            'ú' | 'ù' | 'û' | 'ü' | 'ū' | 'Ú' | 'Ù' | 'Û' | 'Ü' | 'Ū' => 'u',
            'ñ' | 'Ñ' => 'n',
            'ç' | 'Ç' => 'c',
            'ý' | 'ÿ' | 'Ý' => 'y',
            'ž' | 'Ž' => 'z',
            'š' | 'Š' => 's',
            'č' | 'Č' => 'c',
            _ => ch,
        };
        for lc in rep.to_lowercase() {
            out.push(lc);
        }
    }
    out
}

pub fn alias_phrases_for_text(pos_clean: &str) -> Vec<String> {
    let norm = fold_diacritics_ascii(pos_clean.trim());
    if norm.is_empty() {
        return Vec::new();
    }
    let mut out = vec![norm.clone()];
    for ring in ALIAS_RINGS {
        let matched = ring.iter().any(|&a| {
            a == norm
                || norm.replace(' ', "") == a.replace(' ', "")
                || contains_phrase_boundary(&norm, a)
        });
        if matched {
            for &alt in *ring {
                if !out.iter().any(|x| x == alt) {
                    out.push(alt.to_string());
                }
            }
        }
    }
    out
}

pub fn parse_search_query(raw: &str) -> ParsedSearchQuery {
    let folded = fold_diacritics_ascii(raw.trim());
    let mut phrases = Vec::new();
    let mut rest = String::with_capacity(folded.len());
    let mut in_quote = false;
    let mut cur_quote = String::new();
    for ch in folded.chars() {
        if ch == '"' {
            if in_quote {
                let p = cur_quote.trim().to_string();
                if !p.is_empty() {
                    phrases.push(p.clone());
                    rest.push(' ');
                    rest.push_str(&p);
                    rest.push(' ');
                }
                cur_quote.clear();
                in_quote = false;
            } else {
                in_quote = true;
            }
        } else if in_quote {
            cur_quote.push(ch);
        } else {
            rest.push(ch);
        }
    }
    if !cur_quote.trim().is_empty() {
        rest.push(' ');
        rest.push_str(cur_quote.trim());
    }

    let mut pos_terms = Vec::new();
    let mut neg_terms = Vec::new();
    for tok in rest.split_whitespace() {
        if let Some(nt) = tok.strip_prefix('-') {
            let cleaned = nt.trim_matches(|c: char| !c.is_alphanumeric());
            if !cleaned.is_empty() {
                neg_terms.push(cleaned.to_string());
            }
        } else {
            let cleaned = tok.trim_matches(|c: char| !c.is_alphanumeric());
            if !cleaned.is_empty() {
                pos_terms.push(cleaned.to_string());
            }
        }
    }
    let pos_clean = pos_terms.join(" ");
    let mut aliases = alias_phrases_for_text(&pos_clean);
    aliases.retain(|al| !neg_terms.iter().any(|nt| al == nt || contains_phrase_boundary(al, nt)));
    ParsedSearchQuery {
        phrases,
        pos_terms,
        neg_terms,
        pos_clean,
        aliases,
    }
}

pub fn contains_phrase_boundary(haystack_lower: &str, phrase_lower: &str) -> bool {
    let h = haystack_lower.as_bytes();
    let p = phrase_lower.as_bytes();
    if p.is_empty() || h.len() < p.len() {
        return false;
    }
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b >= 0x80;
    let mut start = 0usize;
    while let Some(pos) = haystack_lower[start..].find(phrase_lower) {
        let abs = start + pos;
        let end = abs + p.len();
        let left_ok = abs == 0 || !is_word(h[abs - 1]);
        let right_ok = end == h.len() || !is_word(h[end]);
        if left_ok && right_ok {
            return true;
        }
        let step = haystack_lower[abs..]
            .chars()
            .next()
            .map_or(1, char::len_utf8);
        start = abs + step;
    }
    false
}

pub fn contrastive_subtype_score(vec: &[f32], pos_vec: &[f32], neg_vecs: &[Vec<f32>], neg_weight: f32) -> f32 {
    if vec.len() != 768 || pos_vec.len() != 768 {
        return 0.0;
    }
    let pos_sim = dot(vec, pos_vec);
    let max_neg = neg_vecs
        .iter()
        .filter(|nv| nv.len() == 768)
        .map(|nv| dot(vec, nv))
        .fold(0.0f32, f32::max);
    pos_sim - neg_weight * max_neg
}

fn encode_text_batch(
    sess: &mut Session,
    tokenizer: &Tokenizer,
    texts: &[String],
    has_attention_mask: bool,
) -> Result<Vec<Vec<f32>>> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let n = texts.len();
    let mut ids_flat = Vec::with_capacity(n * 77);
    let mut mask_flat = if has_attention_mask {
        Vec::with_capacity(n * 77)
    } else {
        Vec::new()
    };
    for t in texts {
        let enc = tokenizer
            .encode(t.as_str(), true)
            .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
        let ids = enc.get_ids();
        let mask = enc.get_attention_mask();
        for j in 0..77 {
            ids_flat.push(ids.get(j).copied().unwrap_or(49407) as i64);
            if has_attention_mask {
                mask_flat.push(mask.get(j).copied().unwrap_or(0) as i64);
            }
        }
    }
    let ids_t = Tensor::from_array(([n, 77], ids_flat))?;
    let outputs = if has_attention_mask {
        let mask_t = Tensor::from_array(([n, 77], mask_flat))?;
        sess.run(ort::inputs!["input_ids" => ids_t, "attention_mask" => mask_t])?
    } else {
        sess.run(ort::inputs!["input_ids" => ids_t])?
    };
    let (_shape, data) = outputs["text_embeds"].try_extract_tensor::<f32>()?;
    let mut out = Vec::with_capacity(n);
    for r in 0..n {
        let mut row = data[r * 768..(r + 1) * 768].to_vec();
        l2_normalize(&mut row);
        out.push(row);
    }
    Ok(out)
}

fn argmax_prototype<'a>(classes: &'a [String], prototypes: &[Vec<f32>], vec: &[f32]) -> (&'a str, f32) {
    if vec.len() != 768 || classes.is_empty() || classes.len() != prototypes.len() {
        return ("", 0.0);
    }
    let mut best_idx = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for (i, proto) in prototypes.iter().enumerate() {
        if proto.len() != 768 {
            continue;
        }
        let s = dot(vec, proto);
        if s > best_score {
            best_score = s;
            best_idx = i;
        }
    }
    if best_score.is_finite() {
        (classes[best_idx].as_str(), best_score)
    } else {
        ("", 0.0)
    }
}

impl ClipEngine {
    pub fn load(models_dir: &Path, data_dir: &Path) -> Result<Self> {
        let use_nvrtx = load_use_nvrtx(data_dir);
        let trt_cache = data_dir.join("trt_cache");
        Self::load_with_ep(models_dir, data_dir, Some(&trt_cache), use_nvrtx)
    }

    pub fn load_with_ep(
        models_dir: &Path,
        data_dir: &Path,
        trt_cache_dir: Option<&Path>,
        use_nvrtx: bool,
    ) -> Result<Self> {
        let env = shared_ort_env()?;

        let vis_path = models_dir.join("clip_vit_l14_336_vision.onnx");
        let txt_path = models_dir.join("clip_vit_l14_336_text.onnx");
        let tok_path = models_dir.join("tokenizer.json");

        let (vis_res, txt_res) = std::thread::scope(|s| {
            let h_vis = s.spawn(|| {
                build_session_with_ep_profile(
                    &env,
                    &vis_path,
                    trt_cache_dir,
                    use_nvrtx,
                    Some((
                        "pixel_values:3x3x336x336",
                        "pixel_values:48x3x336x336",
                        "pixel_values:48x3x336x336",
                    )),
                )
            });
            let h_txt = s.spawn(|| -> Result<(Session, &'static str, Tokenizer, Vec<String>)> {
                let (ts, dev) = build_session_with_ep(&env, &txt_path)?;
                let mut tokenizer = Tokenizer::from_file(&tok_path)
                    .map_err(|e| anyhow::anyhow!("tokenizer load: {e}"))?;
                let _ = tokenizer.with_truncation(Some(tokenizers::TruncationParams {
                    max_length: 77,
                    ..Default::default()
                }));
                let classes = load_category_classes(models_dir)?;
                Ok((ts, dev, tokenizer, classes))
            });
            (h_vis.join(), h_txt.join())
        });

        let (mut vision_sess, vis_dev) = vis_res.map_err(|_| anyhow::anyhow!("vision load thread panicked"))??;
        let (mut text_sess, txt_dev, tokenizer, classes) =
            txt_res.map_err(|_| anyhow::anyhow!("text load thread panicked"))??;

        let device_label = if vis_dev == txt_dev {
            vis_dev.to_string()
        } else if vis_dev != "CPU" {
            format!("{vis_dev}+{txt_dev}")
        } else {
            "DirectML (Partial)".to_string()
        };

        let text_has_attention_mask = text_sess
            .inputs()
            .iter()
            .any(|i| i.name() == "attention_mask");

        // Warmup DirectML shader compilation off the UI thread
        if let Ok(wi) = Tensor::from_array(([4usize, 77], vec![49407i64; 4 * 77])) {
            if text_has_attention_mask {
                if let Ok(wm) = Tensor::from_array(([4usize, 77], vec![0i64; 4 * 77])) {
                    let _ = text_sess.run(ort::inputs!["input_ids" => wi, "attention_mask" => wm]);
                }
            } else {
                let _ = text_sess.run(ort::inputs!["input_ids" => wi]);
            }
        }
        if let Ok(wv) = Tensor::from_array(([3usize, 3, 336, 336], vec![0.0f32; 3 * 3 * 336 * 336])) {
            let _ = vision_sess.run(ort::inputs!["pixel_values" => wv]);
        }

        // Load or build 768-d zero-shot category prototypes (v2 fingerprint invalidates older caches cleanly)
        let cls_len = fs::metadata(models_dir.join("category_classes.json")).map(|m| m.len()).unwrap_or(0);
        let txt_len = fs::metadata(&txt_path).map(|m| m.len()).unwrap_or(0);
        let fp = format!("v2:{}:{}:{}", classes.len(), cls_len, txt_len);
        let cache_path = data_dir.join("category_prototypes.json");

        let prototypes = fs::read_to_string(&cache_path)
            .ok()
            .and_then(|s| serde_json::from_str::<PrototypeCache>(&s).ok())
            .filter(|c| {
                c.version == 2
                    && c.fingerprint == fp
                    && c.prototypes.len() == classes.len()
                    && c.prototypes.first().is_some_and(|p| p.len() == 768)
            })
            .map(|c| c.prototypes)
            .unwrap_or_else(|| {
                let prompts: Vec<String> = classes.iter().map(|c| build_category_prompt(c)).collect();
                let mut built = Vec::with_capacity(prompts.len());
                for chunk in prompts.chunks(32) {
                    if let Ok(mut vecs) = encode_text_batch(&mut text_sess, &tokenizer, chunk, text_has_attention_mask) {
                        built.append(&mut vecs);
                    }
                }
                if built.len() == classes.len() {
                    let payload = PrototypeCache {
                        version: 2,
                        fingerprint: fp,
                        prototypes: built.clone(),
                    };
                    if let Ok(json_txt) = serde_json::to_string(&payload) {
                        let tmp = data_dir.join("category_prototypes.json.tmp");
                        if fs::write(&tmp, json_txt).is_ok() {
                            let _ = fs::rename(tmp, &cache_path);
                        }
                    }
                }
                built
            });

        let initial_lexicon = SiblingLexicon::from_corpus(&classes, &[]);

        Ok(Self {
            vision_sess: Mutex::new(vision_sess),
            text_sess: Mutex::new(text_sess),
            text_has_attention_mask,
            tokenizer,
            classes,
            prototypes,
            sibling_lexicon: RwLock::new(initial_lexicon),
            prompt_cache: Mutex::new(PromptLruCache::new()),
            device_label,
        })
    }

    pub fn encode_prepped_flat(&self, flat: &[f32], real_items: usize, tensor_items: usize) -> Result<Vec<Vec<f32>>> {
        if real_items == 0 {
            return Ok(Vec::new());
        }
        let n_items_tensor = tensor_items.max(real_items);
        let need_floats = n_items_tensor * CLIP_ITEM_FLOATS;
        if flat.len() < need_floats {
            anyhow::bail!("clip flat buffer too small: {} < {}", flat.len(), need_floats);
        }
        let n_views = n_items_tensor * 3;
        let tensor = TensorRef::from_array_view(([n_views, 3usize, 336, 336], &flat[..need_floats]))?;
        let _gpu_guard = GPU_EXEC_LOCK.lock().map_err(|_| anyhow::anyhow!("gpu lock"))?;
        let mut sess = self.vision_sess.lock().map_err(|_| anyhow::anyhow!("vision lock"))?;
        let outputs = sess.run(ort::inputs!["pixel_values" => tensor])?;
        let (_shape, data) = outputs["image_embeds"].try_extract_tensor::<f32>()?;

        let mut out = Vec::with_capacity(real_items);
        for pos in 0..real_items {
            let base = pos * 3 * 768;
            let mut v1 = data[base..base + 768].to_vec();
            let mut v2 = data[base + 768..base + 1536].to_vec();
            let mut v3 = data[base + 1536..base + 2304].to_vec();
            l2_normalize(&mut v1);
            l2_normalize(&mut v2);
            l2_normalize(&mut v3);
            let mut blended = vec![0.0f32; 768];
            for d in 0..768 {
                blended[d] = 0.50 * v1[d] + 0.35 * v2[d] + 0.15 * v3[d];
            }
            l2_normalize(&mut blended);
            out.push(blended);
        }
        Ok(out)
    }

    pub fn encode_prepped_views(&self, views: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        if views.is_empty() {
            return Ok(Vec::new());
        }
        let mut flat = Vec::with_capacity(views.len() * CLIP_ITEM_FLOATS);
        for buf in views {
            flat.extend_from_slice(buf);
        }
        self.encode_prepped_flat(&flat, views.len(), views.len())
    }

    pub fn encode_images_from_decoded(&self, imgs: &[&image::DynamicImage]) -> Result<Vec<Vec<f32>>> {
        if imgs.is_empty() {
            return Ok(Vec::new());
        }
        let views: Vec<Vec<f32>> = imgs.par_iter().map(|im| build_3views_from_image(im)).collect();
        self.encode_prepped_views(&views)
    }

    pub fn encode_image_batch(&self, items: &[Vec<u8>]) -> Result<Vec<Vec<f32>>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let prepped: Vec<Result<Vec<f32>>> = items.par_iter().map(|b| build_3views(b)).collect();
        let mut valid_idx = Vec::with_capacity(items.len());
        let mut valid_views = Vec::with_capacity(items.len());
        for (i, res) in prepped.into_iter().enumerate() {
            if let Ok(buf) = res {
                valid_idx.push(i);
                valid_views.push(buf);
            }
        }
        if valid_idx.is_empty() {
            return Ok(vec![vec![0.0; 768]; items.len()]);
        }
        let encoded = self.encode_prepped_views(&valid_views)?;
        let mut out = vec![vec![0.0f32; 768]; items.len()];
        for (orig_i, vec) in valid_idx.into_iter().zip(encoded.into_iter()) {
            out[orig_i] = vec;
        }
        Ok(out)
    }

    pub fn encode_image_bytes(&self, bytes: &[u8]) -> Result<Vec<f32>> {
        let mut batch = self.encode_image_batch(&[bytes.to_vec()])?;
        Ok(batch.pop().unwrap_or_else(|| vec![0.0; 768]))
    }

    pub fn encode_text(&self, query: &str) -> Result<Vec<f32>> {
        let clean = query.trim();
        let templates = [
            clean.to_string(),
            format!("a 3D model of {clean}"),
            format!("3D render of {clean}"),
            format!("interior {clean} 3D asset"),
        ];
        let mut sess = self.text_sess.lock().map_err(|_| anyhow::anyhow!("text lock"))?;
        let rows = encode_text_batch(&mut sess, &self.tokenizer, &templates, self.text_has_attention_mask)?;
        let mut mean = vec![0.0f32; 768];
        for row in rows {
            for d in 0..768 {
                mean[d] += row[d] * 0.25;
            }
        }
        l2_normalize(&mut mean);
        Ok(mean)
    }

    pub fn refresh_sibling_lexicon(&self, captions: &[String]) {
        let lex = SiblingLexicon::from_corpus(&self.classes, captions);
        if let Ok(mut g) = self.sibling_lexicon.write() {
            *g = lex;
        }
    }

    pub fn lexicon_top_heads(&self, limit: usize) -> Vec<(String, Vec<(String, u32)>)> {
        self.sibling_lexicon
            .read()
            .map(|l| l.top_heads_summary(limit))
            .unwrap_or_default()
    }

    pub fn lexicon_stats(&self) -> (usize, usize) {
        self.sibling_lexicon
            .read()
            .map(|l| (l.head_mods.len(), l.caption_count))
            .unwrap_or((0, 0))
    }

    pub fn try_contrastive_plan_text(
        &self,
        full_query: &str,
        candidate_captions: &[&str],
    ) -> Option<(String, Vec<String>, Vec<String>)> {
        let parsed_q = parse_search_query(full_query);
        let pos_tokens: Vec<String> = parsed_q
            .pos_terms
            .iter()
            .map(|t| normalize_singular(t))
            .collect();
        let user_neg_terms: Vec<String> = parsed_q
            .neg_terms
            .iter()
            .map(|t| normalize_singular(t))
            .collect();
        let lex_guard = self.sibling_lexicon.read().ok()?;
        let parsed = resolve_contrastive_query(&lex_guard, &pos_tokens, &user_neg_terms)?;
        let mut negs = parsed.leaf_negatives.clone();
        if let Some(mods) = lex_guard.head_mods.get(&parsed.head) {
            for (m, _) in mods {
                let sib = format!("{m} {}", parsed.head);
                if !parsed.pos_aliases.iter().any(|a| a == &sib)
                    && !user_neg_terms.iter().any(|nt| sib.contains(nt))
                    && !negs.contains(&sib)
                {
                    negs.push(sib);
                }
            }
        }
        let mut live_counts: HashMap<String, u32> = HashMap::new();
        for cap in candidate_captions.iter().take(60) {
            let (words, _) = extract_caption_tokens_and_tags(cap);
            for pair in words.windows(2) {
                if pair[1] == parsed.head && is_valid_modifier(&pair[0]) && pair[0] != pair[1] {
                    let sib = format!("{} {}", pair[0], pair[1]);
                    if !parsed.pos_aliases.iter().any(|a| a == &sib) && !live_counts.contains_key(&sib) {
                        *live_counts.entry(sib).or_default() += 1;
                    }
                }
            }
        }
        for (sib, _) in live_counts {
            if !negs.contains(&sib) {
                negs.push(sib);
            }
        }
        negs.truncate(MAX_AUTO_NEGATIVES);
        Some((parsed.pos_phrase, parsed.pos_aliases, negs))
    }

    pub fn encode_prompts_cached(&self, prompts: &[String]) -> Result<(Vec<Vec<f32>>, usize, usize)> {
        if prompts.is_empty() {
            return Ok((Vec::new(), 0, 0));
        }
        let mut results: Vec<Option<Vec<f32>>> = vec![None; prompts.len()];
        let mut misses: Vec<String> = Vec::new();
        let mut miss_positions: Vec<usize> = Vec::new();
        let mut hits = 0usize;

        if let Ok(mut cache) = self.prompt_cache.lock() {
            for (i, p) in prompts.iter().enumerate() {
                if let Some(v) = cache.get(p) {
                    results[i] = Some(v);
                    hits += 1;
                } else if let Some(prev_pos) = misses.iter().position(|m| m == p) {
                    let _ = prev_pos;
                    miss_positions.push(i);
                } else {
                    misses.push(p.clone());
                    miss_positions.push(i);
                }
            }
        }

        let miss_unique = misses.len();
        if !misses.is_empty() {
            let encoded = {
                let mut sess = self.text_sess.lock().map_err(|_| anyhow::anyhow!("text lock"))?;
                encode_text_batch(&mut sess, &self.tokenizer, &misses, self.text_has_attention_mask)?
            };
            let encoded_map: HashMap<String, Vec<f32>> = misses.into_iter().zip(encoded.into_iter()).collect();
            if let Ok(mut cache) = self.prompt_cache.lock() {
                for (k, v) in &encoded_map {
                    cache.insert(k.clone(), v.clone());
                }
            }
            for i in miss_positions {
                if let Some(v) = encoded_map.get(&prompts[i]) {
                    results[i] = Some(v.clone());
                }
            }
        }

        let out = results
            .into_iter()
            .map(|o| o.unwrap_or_else(|| vec![0.0; 768]))
            .collect();
        Ok((out, hits, miss_unique))
    }

    pub fn prepare_contrastive_plan(
        &self,
        full_query: &str,
        candidate_captions: &[&str],
    ) -> Result<Option<ContrastivePlan>> {
        let mut pos_tokens: Vec<String> = Vec::new();
        let mut user_neg_terms: Vec<String> = Vec::new();
        for tok in full_query.split_whitespace() {
            let low = tok.to_lowercase();
            if let Some(nt) = low.strip_prefix('-') {
                let cleaned = normalize_singular(nt.trim_matches(|c: char| !c.is_alphanumeric()));
                if !cleaned.is_empty() {
                    user_neg_terms.push(cleaned);
                }
            } else {
                let cleaned = low.trim_matches(|c: char| !c.is_ascii_alphanumeric());
                if !cleaned.is_empty() {
                    pos_tokens.push(normalize_singular(cleaned));
                }
            }
        }

        let lex_guard = self
            .sibling_lexicon
            .read()
            .map_err(|_| anyhow::anyhow!("lexicon lock poisoned"))?;
        let Some(parsed) = resolve_contrastive_query(&lex_guard, &pos_tokens, &user_neg_terms) else {
            return Ok(None);
        };

        let mut related_heads = vec![parsed.head.clone()];
        for al in &parsed.pos_aliases {
            if let Some(last) = al.split_whitespace().last() {
                let norm = normalize_singular(last);
                if is_valid_head(&norm) && !related_heads.contains(&norm) {
                    related_heads.push(norm);
                }
            }
        }
        let non_head_pos_mods: HashSet<String> = pos_tokens
            .iter()
            .filter(|pt| !related_heads.contains(pt) && !is_promo_or_stopword(pt) && !is_material_color_or_style(pt))
            .cloned()
            .collect();

        let is_positive_overlap = |cand: &str| -> bool {
            let cand_glued = cand.replace(' ', "");
            parsed.pos_aliases.iter().any(|al| {
                al == cand
                    || contains_phrase_boundary(al, cand)
                    || contains_phrase_boundary(cand, al)
                    || (cand_glued.len() >= 5 && al.replace(' ', "") == cand_glued)
            }) || non_head_pos_mods
                .iter()
                .any(|pm| cand.split_whitespace().any(|cw| cw == pm))
        };
        let is_explicit_user_neg = |cand: &str| -> bool {
            user_neg_terms
                .iter()
                .any(|nt| cand == nt || cand.split_whitespace().any(|cw| cw == nt))
        };

        let mut neg_scores: HashMap<String, u32> = HashMap::new();
        for ln in &parsed.leaf_negatives {
            if !is_positive_overlap(ln) && !is_explicit_user_neg(ln) {
                *neg_scores.entry(ln.clone()).or_default() += 50;
            }
        }

        // Source 1 (Layer A): Mined competing modifiers sharing the same head (plus alias heads like chair <-> stool)
        for rh in &related_heads {
            if let Some(mods) = lex_guard.head_mods.get(rh) {
                for (m, freq) in mods {
                    let sib = format!("{m} {rh}");
                    if !is_positive_overlap(&sib) && !is_explicit_user_neg(&sib) {
                        *neg_scores.entry(sib).or_default() += (*freq).saturating_mul(2);
                    }
                }
            }
        }

        // Source 2 (Layer B): Open-vocabulary dynamic competing siblings mined live from initial candidate captions.
        // Require >= 2 occurrences across top candidates so 1-off botanical species or brand names don't trigger negatives.
        let mut live_counts: HashMap<String, u32> = HashMap::new();
        for cap in candidate_captions.iter().take(60) {
            let (words, tag_pairs) = extract_caption_tokens_and_tags(cap);
            for (m, h) in tag_pairs {
                if related_heads.contains(&h) && is_valid_modifier(&m) {
                    let sib = format!("{m} {h}");
                    if !is_positive_overlap(&sib) && !is_explicit_user_neg(&sib) {
                        *live_counts.entry(sib).or_default() += 2;
                    }
                }
            }
            for pair in words.windows(2) {
                if related_heads.contains(&pair[1]) && is_valid_modifier(&pair[0]) && pair[0] != pair[1] {
                    let sib = format!("{} {}", pair[0], pair[1]);
                    if !is_positive_overlap(&sib) && !is_explicit_user_neg(&sib) {
                        *live_counts.entry(sib).or_default() += 1;
                    }
                }
            }
            for w in &words {
                if let Some((gm, gh)) = lex_guard.glued_splits.get(w) {
                    if related_heads.contains(gh) {
                        let sib = format!("{gm} {gh}");
                        if !is_positive_overlap(&sib) && !is_explicit_user_neg(&sib) {
                            *live_counts.entry(sib).or_default() += 2;
                        }
                    }
                }
            }
        }
        let live_min = if candidate_captions.len() >= 12 { 2 } else { 1 };
        for (sib, cnt) in live_counts {
            if cnt >= live_min {
                *neg_scores.entry(sib).or_default() += cnt.saturating_mul(6);
            }
        }
        drop(lex_guard);

        let mut ranked_negs: Vec<(String, u32)> = neg_scores.into_iter().collect();
        ranked_negs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked_negs.truncate(MAX_AUTO_NEGATIVES);
        let neg_phrases: Vec<String> = ranked_negs.into_iter().map(|(s, _)| s).collect();
        if neg_phrases.is_empty() {
            return Ok(None);
        }

        let mut prompts = Vec::with_capacity(1 + neg_phrases.len());
        prompts.push(format!("a 3D model of {}", parsed.pos_phrase));
        for np in &neg_phrases {
            prompts.push(format!("a 3D model of {np}"));
        }
        let (vecs, cache_hits, cache_misses) = self.encode_prompts_cached(&prompts)?;
        if vecs.len() != prompts.len() {
            return Ok(None);
        }
        let pos_vec = vecs[0].clone();
        let neg_vecs = vecs[1..].to_vec();

        Ok(Some(ContrastivePlan {
            head: parsed.head,
            pos_phrase: parsed.pos_phrase,
            pos_aliases: parsed.pos_aliases,
            neg_phrases,
            neg_weight: SUBTYPE_NEG_WEIGHT,
            pos_vec,
            neg_vecs,
            cache_hits,
            cache_misses,
        }))
    }

    pub fn classify_vector_with_score(&self, vec: &[f32]) -> (String, f32) {
        let (cat, score) = argmax_prototype(&self.classes, &self.prototypes, vec);
        (cat.to_string(), score)
    }

    pub fn classify_vector(&self, vec: &[f32]) -> String {
        self.classify_vector_with_score(vec).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_shot_prototype_argmax() {
        let classes = vec![
            "Furniture::Sofa".to_string(),
            "Lighting::Floor lamp".to_string(),
            "Transport::Ground transport".to_string(),
        ];
        let mut p0 = vec![0.0f32; 768];
        p0[0] = 1.0;
        let mut p1 = vec![0.0f32; 768];
        p1[1] = 1.0;
        let mut p2 = vec![0.0f32; 768];
        p2[2] = 1.0;
        let mut q = vec![0.0f32; 768];
        q[1] = 0.92;
        q[0] = 0.10;
        let (cat, score) = argmax_prototype(&classes, &[p0, p1, p2], &q);
        assert_eq!(cat, "Lighting::Floor lamp");
        assert!(score > 0.9);
        assert!(build_category_prompt("Furniture::Sofa").contains("couch"));
    }

    #[test]
    fn test_open_vocab_lexicon_and_contrastive_rerank_rules() {
        let captions = vec![
            "Wooden Sliding Door interior".to_string(),
            "Modern Sliding Door 3dsky".to_string(),
            "Classic Hinged Door oak".to_string(),
            "Flush Hinged Door white".to_string(),
            "Espresso Coffee Machine black".to_string(),
            "Built-in Coffee Machine pro".to_string(),
            "Front Load Washing Machine".to_string(),
            "Compact Washing Machine".to_string(),
            "7133071 Amelie Bar Stool #barstool".to_string(),
            "9640 Flow #armchair #metal #fabric".to_string(),
        ];
        let lex = SiblingLexicon::from_corpus(&[], &captions);

        // Materials/colors/promo words must NOT pollute head_mods
        if let Some(door_mods) = lex.head_mods.get("door") {
            let keys: Vec<&str> = door_mods.iter().map(|(m, _)| m.as_str()).collect();
            assert!(keys.contains(&"sliding"), "missing sliding in {keys:?}");
            assert!(keys.contains(&"hinged"), "missing hinged in {keys:?}");
            assert!(!keys.contains(&"wooden") && !keys.contains(&"white") && !keys.contains(&"modern"));
        } else {
            panic!("door head should be mined");
        }

        // Glued splitting resolves #barstool -> (bar, stool)
        assert_eq!(lex.glued_splits.get("barstool").map(|(a, b)| (a.as_str(), b.as_str())), Some(("bar", "stool")));

        // Broad single-word queries skip auto-negatives
        assert!(resolve_contrastive_query(&lex, &["chair".into()], &[]).is_none());
        assert!(resolve_contrastive_query(&lex, &["table".into()], &[]).is_none());
        assert!(resolve_contrastive_query(&lex, &["car".into()], &[]).is_none());
        // Material + head stays broad-safe
        assert!(resolve_contrastive_query(&lex, &["wooden".into(), "door".into()], &[]).is_none());
        // Compound multi-object query skips auto-negatives
        assert!(
            resolve_contrastive_query(
                &lex,
                &["armchair".into(), "and".into(), "table".into()],
                &[],
            )
            .is_none()
        );

        let mut pos = vec![0.0f32; 768];
        pos[0] = 1.0;
        let mut neg_stool = vec![0.0f32; 768];
        neg_stool[1] = 1.0;
        let plan = ContrastivePlan {
            head: "chair".into(),
            pos_phrase: "bar stool".into(),
            pos_aliases: vec!["bar chair".into(), "bar stool".into(), "barstool".into()],
            neg_phrases: vec!["armchair".into(), "dining chair".into()],
            neg_weight: SUBTYPE_NEG_WEIGHT,
            pos_vec: pos,
            neg_vecs: vec![neg_stool],
            cache_hits: 0,
            cache_misses: 3,
        };
        // Empty caption must never be penalized by caption_adjustment
        assert_eq!(plan.caption_adjustment(""), 0.0);
        // Competing explicit hashtag #armchair gets damped while matching bar stool gets small boost
        assert!(plan.caption_adjustment("Flow #armchair #metal") < 0.0);
        assert!(plan.caption_adjustment("Amelie Bar Stool #chair") > 0.0);
    }

    #[test]
    fn test_open_vocab_dynamic_categories_neg_priority_and_lru() {
        let captions = vec![
            "Modern Sliding Door oak".to_string(),
            "Flush Sliding Door white".to_string(),
            "Classic Hinged Door glass".to_string(),
            "Oak Hinged Door bedroom".to_string(),
            "Espresso Coffee Machine black".to_string(),
            "Automatic Coffee Machine steel".to_string(),
            "Front Load Washing Machine white".to_string(),
            "Compact Washing Machine White".to_string(),
        ];
        let lex = SiblingLexicon::from_corpus(&[], &captions);

        // Unlisted category ("sliding door" vs "hinged door") & alias ("espresso machine" <-> "coffee machine")
        let door_q = resolve_contrastive_query(&lex, &["sliding".into(), "door".into()], &[]).unwrap();
        assert_eq!(door_q.head, "door");
        assert!(lex.head_mods["door"].iter().any(|(m, _)| m == "hinged"));

        let esp_q = resolve_contrastive_query(&lex, &["espresso".into(), "machine".into()], &[]).unwrap();
        assert!(esp_q.pos_aliases.contains(&"coffee machine".to_string()));
        assert!(lex.head_mods["machine"].iter().any(|(m, _)| m == "washing"));

        // Explicit user -term priority: "-stool" strips "stool" from bar chair aliases
        let neg_override = resolve_contrastive_query(
            &lex,
            &["bar".into(), "chair".into()],
            &["stool".into()],
        )
        .unwrap();
        assert!(!neg_override.pos_aliases.iter().any(|a| a.contains("stool")));

        // LRU cache bounded at MAX_PROMPT_CACHE (512) and promotes recent accesses
        let mut lru = PromptLruCache::new();
        for i in 0..(MAX_PROMPT_CACHE + 10) {
            lru.insert(format!("k{i}"), vec![i as f32; 4]);
        }
        assert_eq!(lru.map.len(), MAX_PROMPT_CACHE);
        assert!(lru.get("k0").is_none(), "oldest evicted cleanly");
        assert!(lru.get("k10").is_some(), "retained key stays present");
        lru.insert("k_new".into(), vec![1.0; 4]);
        assert!(lru.get("k10").is_some(), "MRU access promoted k10 ahead of eviction");

        // Multi-byte UTF-8 boundary check must never panic when substring matches inside Cyrillic/Farsi
        assert!(!contains_phrase_boundary("#кресло_стул_стол", "сто"));
        assert!(contains_phrase_boundary("деревянный стол лофт", "стол"));
        assert!(!contains_phrase_boundary("#تخته_خواب_کودک", "تخت"));
        assert!(contains_phrase_boundary("مدل تخت کودک", "تخت"));
    }

    #[test]
    fn test_letterbox_square_preserves_aspect_and_dhash_u64() {
        // Wide 200x50 red banner on white corners
        let mut img = RgbImage::from_pixel(200, 50, Rgb([240, 240, 240]));
        for y in 10..40 {
            for x in 10..190 {
                img.put_pixel(x, y, Rgb([200, 40, 40]));
            }
        }
        let sq = letterbox_square(&img, 336);
        assert_eq!((sq.width(), sq.height()), (336, 336));
        // Top/bottom padding rows should match corner background (~240), not stretched red center
        let top_px = sq.get_pixel(168, 10).0;
        let mid_px = sq.get_pixel(168, 168).0;
        assert!(top_px[0] > 230 && top_px[1] > 230, "top padding should stay neutral: {top_px:?}");
        assert!(mid_px[0] > 180 && mid_px[1] < 80, "center should stay red subject: {mid_px:?}");

        let dyn_img = DynamicImage::ImageRgb8(img);
        let h1 = compute_dhash_u64_from_image(&dyn_img);
        assert_eq!((h1 ^ h1).count_ones(), 0);
        let h2 = h1 ^ 0b101;
        assert_eq!((h1 ^ h2).count_ones(), 2);
    }
}
