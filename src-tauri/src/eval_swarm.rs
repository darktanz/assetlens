use crate::inference::{contains_phrase_boundary, ClipEngine};
use crate::shape::ShapeEngine;
use crate::storage::{SearchResultItem, StorageEngine};
use crate::{search_image_core, search_text_core};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Cursor;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Deserialize)]
struct BenchFile {
    albums: Vec<ImgQueryItem>,
    codepairs: Vec<ImgQueryItem>,
    anchors: Vec<ImgQueryItem>,
    text_queries: Vec<TextQueryItem>,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct ImgQueryItem {
    id: String,
    kind: String,
    master: String,
    category: String,
    query_uid: i64,
    query_caption: String,
    positive_uids: Vec<i64>,
    split: String,
}

#[derive(Deserialize)]
struct TextQueryItem {
    id: String,
    master: String,
    query: String,
    good_cats: Vec<String>,
    good_kws: Vec<String>,
    bad_kws: Vec<String>,
    split: String,
}

#[derive(Serialize, Default, Clone)]
struct AggMetrics {
    n: usize,
    recall_at_1: f64,
    recall_at_5: f64,
    recall_at_10: f64,
    mrr: f64,
    ndcg_at_10: f64,
    cat_at_10: f64,
    precision_at_10: f64,
    hard_neg_reject: f64,
    p50_ms: f64,
    p95_ms: f64,
}

#[derive(Serialize)]
struct FailureSample {
    id: String,
    mode: String,
    split: String,
    master: String,
    kind: String,
    query_uid: i64,
    positive_uids: Vec<i64>,
    query_text: String,
    top_uids: Vec<i64>,
    top_cats: Vec<String>,
}

#[derive(Serialize)]
struct EvalReport {
    label: String,
    split_filter: String,
    modes: BTreeMap<String, ModeReport>,
    failures: Vec<FailureSample>,
}

#[derive(Serialize)]
struct ModeReport {
    tune: SplitReport,
    heldout: SplitReport,
    by_kind_tune: BTreeMap<String, AggMetrics>,
    by_kind_heldout: BTreeMap<String, AggMetrics>,
}

#[derive(Serialize, Default)]
struct SplitReport {
    overall: AggMetrics,
    by_master: BTreeMap<String, AggMetrics>,
}

struct QueryEvalRow {
    master: String,
    kind: String,
    split: String,
    r1: f64,
    r5: f64,
    r10: f64,
    mrr: f64,
    ndcg10: f64,
    cat10: f64,
    p10: f64,
    hn_reject: f64,
    ms: f64,
}

fn aggregate_rows(rows: &[&QueryEvalRow]) -> AggMetrics {
    let n = rows.len();
    if n == 0 {
        return AggMetrics::default();
    }
    let nf = n as f64;
    let mut lats: Vec<f64> = rows.iter().map(|r| r.ms).collect();
    lats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50 = lats[lats.len() / 2];
    let p95 = lats[((lats.len() as f64 * 0.95).floor() as usize).min(lats.len() - 1)];
    AggMetrics {
        n,
        recall_at_1: rows.iter().map(|r| r.r1).sum::<f64>() / nf,
        recall_at_5: rows.iter().map(|r| r.r5).sum::<f64>() / nf,
        recall_at_10: rows.iter().map(|r| r.r10).sum::<f64>() / nf,
        mrr: rows.iter().map(|r| r.mrr).sum::<f64>() / nf,
        ndcg_at_10: rows.iter().map(|r| r.ndcg10).sum::<f64>() / nf,
        cat_at_10: rows.iter().map(|r| r.cat10).sum::<f64>() / nf,
        precision_at_10: rows.iter().map(|r| r.p10).sum::<f64>() / nf,
        hard_neg_reject: rows.iter().map(|r| r.hn_reject).sum::<f64>() / nf,
        p50_ms: p50,
        p95_ms: p95,
    }
}

fn build_mode_report(rows: &[QueryEvalRow]) -> ModeReport {
    let split_for = |sp: &str| -> SplitReport {
        let sub: Vec<&QueryEvalRow> = rows.iter().filter(|r| r.split == sp).collect();
        let overall = aggregate_rows(&sub);
        let mut by_m_map: BTreeMap<String, Vec<&QueryEvalRow>> = BTreeMap::new();
        for r in sub {
            by_m_map.entry(r.master.clone()).or_default().push(r);
        }
        let mut by_master = BTreeMap::new();
        for (m, lst) in by_m_map {
            by_master.insert(m, aggregate_rows(&lst));
        }
        SplitReport { overall, by_master }
    };
    let kind_for = |sp: &str| -> BTreeMap<String, AggMetrics> {
        let mut by_k: BTreeMap<String, Vec<&QueryEvalRow>> = BTreeMap::new();
        for r in rows.iter().filter(|r| r.split == sp) {
            by_k.entry(r.kind.clone()).or_default().push(r);
        }
        by_k.into_iter().map(|(k, v)| (k, aggregate_rows(&v))).collect()
    };
    ModeReport {
        tune: split_for("tune"),
        heldout: split_for("heldout"),
        by_kind_tune: kind_for("tune"),
        by_kind_heldout: kind_for("heldout"),
    }
}

fn encode_jpeg(im: &image::DynamicImage) -> Vec<u8> {
    let mut out = Vec::new();
    let rgb = im.to_rgb8();
    let _ = rgb.write_to(&mut Cursor::new(&mut out), image::ImageFormat::Jpeg);
    out
}

fn crop_70_bytes(raw: &[u8]) -> Option<Vec<u8>> {
    let im = image::load_from_memory(raw).ok()?;
    let (w, h) = (im.width(), im.height());
    let cropped = im.crop_imm(0, h / 10, (w * 7 / 10).max(32), (h * 8 / 10).max(32));
    Some(encode_jpeg(&cropped))
}

fn color_swap_bytes(raw: &[u8]) -> Option<Vec<u8>> {
    let im = image::load_from_memory(raw).ok()?;
    let mut rgb = im.to_rgb8();
    for px in rgb.pixels_mut() {
        let [r, g, b] = px.0;
        px.0 = [b, r, (255u8).saturating_sub(g / 2)];
    }
    Some(encode_jpeg(&image::DynamicImage::ImageRgb8(rgb)))
}

fn clean_caption_refine(cap: &str) -> String {
    cap.split_whitespace()
        .filter(|w| !w.starts_with('#') && !w.chars().next().is_some_and(|c| c.is_ascii_digit()))
        .take(4)
        .collect::<Vec<_>>()
        .join(" ")
}

fn eval_rank_metrics(
    hits: &[SearchResultItem],
    exclude_uid: Option<i64>,
    pos_set: &HashSet<i64>,
    expected_master: &str,
) -> (f64, f64, f64, f64, f64, f64) {
    let filtered: Vec<&SearchResultItem> = hits
        .iter()
        .filter(|h| Some(h.uid) != exclude_uid)
        .take(10)
        .collect();
    let first_rank = filtered.iter().position(|h| pos_set.contains(&h.uid));
    let r1 = if first_rank == Some(0) { 1.0 } else { 0.0 };
    let r5 = if first_rank.is_some_and(|p| p < 5) { 1.0 } else { 0.0 };
    let r10 = if first_rank.is_some() { 1.0 } else { 0.0 };
    let mrr = first_rank.map(|p| 1.0 / (p + 1) as f64).unwrap_or(0.0);

    let mut dcg = 0.0f64;
    for (i, h) in filtered.iter().enumerate() {
        if pos_set.contains(&h.uid) {
            dcg += 1.0 / ((i + 2) as f64).log2();
        }
    }
    let idcg_n = pos_set.len().min(10).max(1);
    let idcg: f64 = (0..idcg_n).map(|i| 1.0 / ((i + 2) as f64).log2()).sum();
    let ndcg10 = if idcg > 0.0 { dcg / idcg } else { 0.0 };

    let exp_low = expected_master.to_lowercase();
    let cat_hits = filtered
        .iter()
        .filter(|h| h.category.to_lowercase().starts_with(&exp_low))
        .count();
    let cat10 = cat_hits as f64 / filtered.len().max(1) as f64;
    (r1, r5, r10, mrr, ndcg10, cat10)
}

#[test]
#[ignore]
fn run_eval_swarm() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf();
    let data_dir = root.join("data");
    let models_dir = root.join("models");
    let eval_dir = root.join("eval_swarm");
    let eval_tmp = std::env::temp_dir().join("assetlens_swarm_bench_tmp");
    let _ = fs::remove_dir_all(&eval_tmp);
    fs::create_dir_all(&eval_tmp).unwrap();

    let label = std::env::var("ASSETLENS_EVAL_LABEL").unwrap_or_else(|_| "latest".to_string());
    let split_filter = std::env::var("ASSETLENS_EVAL_SPLIT").unwrap_or_else(|_| "all".to_string());
    let mode_filter = std::env::var("ASSETLENS_EVAL_MODES").unwrap_or_else(|_| "all".to_string());
    let use_patch_rerank = std::env::var("ASSETLENS_EVAL_PATCH_RERANK")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let want_mode = |m: &str| mode_filter == "all" || mode_filter.split(',').any(|x| x.trim() == m);

    let bench: BenchFile = serde_json::from_str(
        &fs::read_to_string(eval_dir.join("benchmark_v1.json")).expect("read benchmark_v1.json"),
    )
    .expect("parse benchmark_v1.json");

    let storage = StorageEngine::open(data_dir).expect("open StorageEngine");
    let clip = ClipEngine::load(&models_dir, &eval_tmp).expect("load ClipEngine");
    let captions = storage.load_indexed_captions().expect("load captions");
    clip.refresh_sibling_lexicon(&captions);
    let shape_eng = ShapeEngine::load_with_options(&models_dir, None, true)
        .expect("load ShapeEngine")
        .expect("ShapeEngine present");

    let want_split = |sp: &str| split_filter == "all" || sp == split_filter;

    // Prepare image bytes once per query_uid
    let mut img_tasks: Vec<(&ImgQueryItem, Option<i64>, Vec<u8>)> = Vec::new();
    for q in bench.albums.iter().chain(bench.codepairs.iter()) {
        if !want_split(&q.split) {
            continue;
        }
        if let Some(b) = storage.get_thumb_bytes(q.query_uid) {
            img_tasks.push((q, Some(q.query_uid), b));
        }
    }
    for q in &bench.anchors {
        if !want_split(&q.split) {
            continue;
        }
        if let Some(b) = storage.get_thumb_bytes(q.query_uid) {
            if let Some(cb) = crop_70_bytes(&b) {
                img_tasks.push((q, None, cb));
            }
            if let Some(sb) = color_swap_bytes(&b) {
                img_tasks.push((q, None, sb));
            }
        }
    }

    let mut modes_out: BTreeMap<String, ModeReport> = BTreeMap::new();
    let mut failures: Vec<FailureSample> = Vec::new();

    let img_modes = [
        ("auto_default", "auto", true, true, false),
        ("auto_rgb", "auto", true, false, false),
        ("clip_only", "clip", false, false, false),
        ("shape_focus", "shape", true, false, false),
        ("hybrid_img_txt", "auto", true, false, true),
    ];

    for (mode_name, eng_mode, cutout_on, shape_only, use_txt) in img_modes {
        if !want_mode(mode_name) {
            continue;
        }
        let mut rows: Vec<QueryEvalRow> = Vec::new();
        for (idx, (q, excl_uid, bytes)) in img_tasks.iter().enumerate() {
            // Hybrid runs on albums + codepairs + cropped anchors (avoid text leaking on pure color swap? keep all!)
            let tq = if use_txt {
                clean_caption_refine(&q.query_caption)
            } else {
                String::new()
            };
            let t0 = Instant::now();
            let hits = search_image_core(
                &clip,
                Some(&shape_eng),
                &storage,
                bytes,
                &tq,
                "auto",
                eng_mode,
                15,
                &[],
                &[],
                cutout_on,
                shape_only,
                use_patch_rerank,
            )
            .unwrap_or_default();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let pos_set: HashSet<i64> = q.positive_uids.iter().copied().collect();
            let (r1, r5, r10, mrr, ndcg10, cat10) =
                eval_rank_metrics(&hits, *excl_uid, &pos_set, &q.master);
            let variant_tag = if excl_uid.is_some() {
                q.kind.clone()
            } else if idx % 2 == 0 {
                "crop70".to_string()
            } else {
                "colorswap".to_string()
            };

            if r10 == 0.0 && failures.len() < 80 && (mode_name == "auto_default" || mode_name == "auto_rgb") {
                failures.push(FailureSample {
                    id: format!("{}_{}", q.id, variant_tag),
                    mode: mode_name.to_string(),
                    split: q.split.clone(),
                    master: q.master.clone(),
                    kind: variant_tag.clone(),
                    query_uid: q.query_uid,
                    positive_uids: q.positive_uids.clone(),
                    query_text: tq.clone(),
                    top_uids: hits.iter().filter(|h| Some(h.uid) != *excl_uid).take(5).map(|h| h.uid).collect(),
                    top_cats: hits.iter().filter(|h| Some(h.uid) != *excl_uid).take(5).map(|h| h.category.clone()).collect(),
                });
            }

            rows.push(QueryEvalRow {
                master: q.master.clone(),
                kind: variant_tag,
                split: q.split.clone(),
                r1,
                r5,
                r10,
                mrr,
                ndcg10,
                cat10,
                p10: cat10,
                hn_reject: 1.0,
                ms,
            });
        }
        let rep = build_mode_report(&rows);
        println!(
            "[MODE {:<14}] TUNE(n={}): R@1={:.3} R@5={:.3} R@10={:.3} MRR={:.3} nDCG={:.3} Cat@10={:.3} p50={:.1}ms p95={:.1}ms | HELD(n={}): R@1={:.3} R@5={:.3} R@10={:.3} MRR={:.3} Cat@10={:.3}",
            mode_name,
            rep.tune.overall.n, rep.tune.overall.recall_at_1, rep.tune.overall.recall_at_5, rep.tune.overall.recall_at_10, rep.tune.overall.mrr, rep.tune.overall.ndcg_at_10, rep.tune.overall.cat_at_10, rep.tune.overall.p50_ms, rep.tune.overall.p95_ms,
            rep.heldout.overall.n, rep.heldout.overall.recall_at_1, rep.heldout.overall.recall_at_5, rep.heldout.overall.recall_at_10, rep.heldout.overall.mrr, rep.heldout.overall.cat_at_10
        );
        modes_out.insert(mode_name.to_string(), rep);
    }

    // Text Search Evaluation across all 14 masters
    if want_mode("text_search") {
    let mut txt_rows: Vec<QueryEvalRow> = Vec::new();
    for tq in &bench.text_queries {
        if !want_split(&tq.split) {
            continue;
        }
        let t0 = Instant::now();
        let hits = search_text_core(&clip, &storage, &tq.query, "all", 20, &[], &[]).unwrap_or_default();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let top10: Vec<&SearchResultItem> = hits.iter().take(10).collect();
        let mut good_cnt = 0usize;
        let mut bad_cnt = 0usize;
        let mut first_good: Option<usize> = None;
        let mut dcg = 0.0f64;
        for (i, r) in top10.iter().enumerate() {
            let lc = r.category.to_lowercase();
            let lcap = r.caption.to_lowercase();
            let is_bad = !lcap.is_empty()
                && tq.bad_kws
                    .iter()
                    .any(|bk| contains_phrase_boundary(&lcap, &bk.to_lowercase()));
            let is_good = !is_bad
                && (tq.good_cats.iter().any(|gc| lc.contains(&gc.to_lowercase()))
                    || (!lcap.is_empty()
                        && tq.good_kws
                            .iter()
                            .any(|gk| contains_phrase_boundary(&lcap, &gk.to_lowercase()))));
            if is_bad {
                bad_cnt += 1;
            }
            if is_good {
                good_cnt += 1;
                if first_good.is_none() {
                    first_good = Some(i);
                }
                dcg += 1.0 / ((i + 2) as f64).log2();
            }
        }
        let idcg: f64 = (0..top10.len().max(1)).map(|i| 1.0 / ((i + 2) as f64).log2()).sum();
        let p10 = good_cnt as f64 / top10.len().max(1) as f64;
        let hn_reject = 1.0 - (bad_cnt as f64 / top10.len().max(1) as f64);
        let r1 = if first_good == Some(0) { 1.0 } else { 0.0 };
        let r5 = if first_good.is_some_and(|p| p < 5) { 1.0 } else { 0.0 };
        let r10 = if first_good.is_some() { 1.0 } else { 0.0 };
        let mrr = first_good.map(|p| 1.0 / (p + 1) as f64).unwrap_or(0.0);
        if (p10 < 0.6 || bad_cnt > 0) && failures.len() < 110 {
            failures.push(FailureSample {
                id: tq.id.clone(),
                mode: "text_search".to_string(),
                split: tq.split.clone(),
                master: tq.master.clone(),
                kind: "text".to_string(),
                query_uid: 0,
                positive_uids: Vec::new(),
                query_text: tq.query.clone(),
                top_uids: top10.iter().take(5).map(|h| h.uid).collect(),
                top_cats: top10.iter().take(5).map(|h| h.category.clone()).collect(),
            });
        }
        txt_rows.push(QueryEvalRow {
            master: tq.master.clone(),
            kind: "text".to_string(),
            split: tq.split.clone(),
            r1,
            r5,
            r10,
            mrr,
            ndcg10: if idcg > 0.0 { dcg / idcg } else { 0.0 },
            cat10: p10,
            p10,
            hn_reject,
            ms,
        });
    }
    let txt_rep = build_mode_report(&txt_rows);
    println!(
        "[MODE {:<14}] TUNE(n={}): Hit@1={:.3} Hit@5={:.3} P@10={:.3} MRR={:.3} HN_Rej={:.3} p50={:.1}ms p95={:.1}ms | HELD(n={}): Hit@1={:.3} P@10={:.3} MRR={:.3} HN_Rej={:.3}",
        "text_search",
        txt_rep.tune.overall.n, txt_rep.tune.overall.recall_at_1, txt_rep.tune.overall.recall_at_5, txt_rep.tune.overall.precision_at_10, txt_rep.tune.overall.mrr, txt_rep.tune.overall.hard_neg_reject, txt_rep.tune.overall.p50_ms, txt_rep.tune.overall.p95_ms,
        txt_rep.heldout.overall.n, txt_rep.heldout.overall.recall_at_1, txt_rep.heldout.overall.precision_at_10, txt_rep.heldout.overall.mrr, txt_rep.heldout.overall.hard_neg_reject
    );
    modes_out.insert("text_search".to_string(), txt_rep);
    }

    let report = EvalReport {
        label: label.clone(),
        split_filter,
        modes: modes_out,
        failures,
    };
    let out_file = eval_dir.join(format!("results_{label}.json"));
    fs::write(&out_file, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    let _ = fs::remove_dir_all(&eval_tmp);
}
