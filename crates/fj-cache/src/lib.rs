#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

pub mod backend;
pub mod eviction;
pub mod legacy_parity;
pub mod persistence;
pub mod stability;

pub use backend::CachedArtifact;

use fj_core::{CompatibilityMode, Jaxpr, Transform};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

pub const CACHE_KEY_NAMESPACE: &str = "fjx-v3";
const CACHE_KEY_PAYLOAD_VERSION: &str = "3";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheKeyInput {
    pub mode: CompatibilityMode,
    pub backend: String,
    pub jaxpr: Jaxpr,
    pub transform_stack: Vec<Transform>,
    pub compile_options: BTreeMap<String, String>,
    pub custom_hook: Option<String>,
    pub unknown_incompatible_features: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheKey {
    pub namespace: &'static str,
    pub digest_hex: String,
}

impl Hash for CacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write(self.namespace.as_bytes());
        state.write_u8(b'-');
        state.write(self.digest_hex.as_bytes());
    }
}

impl CacheKey {
    #[must_use]
    pub fn as_string(&self) -> String {
        let mut key = String::with_capacity(self.namespace.len() + 1 + self.digest_hex.len());
        key.push_str(self.namespace);
        key.push('-');
        key.push_str(&self.digest_hex);
        key
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheKeyError {
    UnknownIncompatibleFeatures { features: Vec<String> },
}

impl std::fmt::Display for CacheKeyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownIncompatibleFeatures { features } => {
                write!(
                    f,
                    "strict mode rejected unknown incompatible features: {}",
                    features.join(",")
                )
            }
        }
    }
}

impl std::error::Error for CacheKeyError {}

pub fn build_cache_key(input: &CacheKeyInput) -> Result<CacheKey, CacheKeyError> {
    if input.mode == CompatibilityMode::Strict && !input.unknown_incompatible_features.is_empty() {
        return Err(CacheKeyError::UnknownIncompatibleFeatures {
            features: input.unknown_incompatible_features.clone(),
        });
    }

    let input_ref = CacheKeyInputRef {
        mode: input.mode,
        backend: &input.backend,
        jaxpr: &input.jaxpr,
        transform_stack: &input.transform_stack,
        compile_options: &input.compile_options,
        custom_hook: input.custom_hook.as_deref(),
        unknown_incompatible_features: &input.unknown_incompatible_features,
    };
    build_cache_key_ref(&input_ref)
}

#[must_use]
pub fn compatibility_matrix_row(input: &CacheKeyInput) -> String {
    format!(
        "mode={:?},backend={},unknown_features={}",
        input.mode,
        input.backend,
        input.unknown_incompatible_features.join(";")
    )
}

pub struct CacheKeyInputRef<'a> {
    pub mode: CompatibilityMode,
    pub backend: &'a str,
    pub jaxpr: &'a Jaxpr,
    pub transform_stack: &'a [Transform],
    pub compile_options: &'a BTreeMap<String, String>,
    pub custom_hook: Option<&'a str>,
    pub unknown_incompatible_features: &'a [String],
}

pub fn build_cache_key_ref(input: &CacheKeyInputRef<'_>) -> Result<CacheKey, CacheKeyError> {
    if input.mode == CompatibilityMode::Strict && !input.unknown_incompatible_features.is_empty() {
        return Err(CacheKeyError::UnknownIncompatibleFeatures {
            features: input.unknown_incompatible_features.to_vec(),
        });
    }

    // Stream typed, length-framed key material directly into the hasher. User-
    // controlled strings must never be delimiter-joined or they can alias.
    let mut hasher = Sha256::new();
    hash_canonical_payload_ref(&mut hasher, input);
    let digest = hasher.finalize();

    Ok(CacheKey {
        namespace: CACHE_KEY_NAMESPACE,
        digest_hex: bytes_to_hex(&digest),
    })
}

/// Map CompatibilityMode to its stable cache-key string representation.
#[inline]
fn mode_str(mode: CompatibilityMode) -> &'static str {
    match mode {
        CompatibilityMode::Strict => "Strict",
        CompatibilityMode::Hardened => "Hardened",
    }
}

trait CachePayloadSink {
    fn write_bytes(&mut self, bytes: &[u8]);
}

impl CachePayloadSink for Sha256 {
    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        Digest::update(self, bytes);
    }
}

#[inline]
fn write_usize_decimal<S: CachePayloadSink>(sink: &mut S, value: usize) {
    if value < 10 {
        let bytes = [b'0' + value as u8];
        sink.write_bytes(&bytes);
        return;
    }
    if value < 100 {
        let bytes = [b'0' + (value / 10) as u8, b'0' + (value % 10) as u8];
        sink.write_bytes(&bytes);
        return;
    }

    let mut buf = [0_u8; 20];
    let mut cursor = buf.len();
    let mut remaining = value;

    while remaining > 0 {
        cursor -= 1;
        buf[cursor] = b'0' + (remaining % 10) as u8;
        remaining /= 10;
    }

    sink.write_bytes(&buf[cursor..]);
}

#[inline]
fn write_len_prefixed<S: CachePayloadSink>(sink: &mut S, value: &str) {
    write_usize_decimal(sink, value.len());
    sink.write_bytes(b":");
    sink.write_bytes(value.as_bytes());
    sink.write_bytes(b";");
}

#[inline]
fn write_scalar_field<S: CachePayloadSink>(sink: &mut S, label: &str, value: &str) {
    sink.write_bytes(b"S");
    write_len_prefixed(sink, label);
    write_len_prefixed(sink, value);
}

#[inline]
fn write_list_start<S: CachePayloadSink>(sink: &mut S, label: &str, len: usize) {
    sink.write_bytes(b"L");
    write_len_prefixed(sink, label);
    write_usize_decimal(sink, len);
    sink.write_bytes(b";");
}

#[inline]
fn write_list_item<S: CachePayloadSink>(sink: &mut S, value: &str) {
    sink.write_bytes(b"I");
    write_len_prefixed(sink, value);
}

#[inline]
fn write_map_start<S: CachePayloadSink>(sink: &mut S, label: &str, len: usize) {
    sink.write_bytes(b"M");
    write_len_prefixed(sink, label);
    write_usize_decimal(sink, len);
    sink.write_bytes(b";");
}

#[inline]
fn write_map_entry<S: CachePayloadSink>(sink: &mut S, key: &str, value: &str) {
    sink.write_bytes(b"K");
    write_len_prefixed(sink, key);
    sink.write_bytes(b"V");
    write_len_prefixed(sink, value);
}

#[inline]
fn write_optional_string<S: CachePayloadSink>(sink: &mut S, label: &str, value: Option<&str>) {
    sink.write_bytes(b"O");
    write_len_prefixed(sink, label);
    match value {
        Some(value) => {
            sink.write_bytes(b"S");
            write_len_prefixed(sink, value);
        }
        None => sink.write_bytes(b"N;"),
    }
}

fn write_canonical_payload_ref<S: CachePayloadSink>(sink: &mut S, input: &CacheKeyInputRef<'_>) {
    write_scalar_field(sink, "payload_version", CACHE_KEY_PAYLOAD_VERSION);
    write_scalar_field(sink, "mode", mode_str(input.mode));
    write_scalar_field(sink, "backend", input.backend);

    write_list_start(sink, "transforms", input.transform_stack.len());
    for transform in input.transform_stack {
        write_list_item(sink, transform.as_str());
    }

    write_map_start(sink, "compile_options", input.compile_options.len());
    for (key, value) in input.compile_options {
        write_map_entry(sink, key, value);
    }

    write_optional_string(sink, "custom_hook", input.custom_hook);

    write_list_start(
        sink,
        "unknown_incompatible_features",
        input.unknown_incompatible_features.len(),
    );
    for feature in input.unknown_incompatible_features {
        write_list_item(sink, feature);
    }

    let jaxpr_fingerprint = input.jaxpr.canonical_fingerprint();
    write_scalar_field(sink, "jaxpr", &jaxpr_fingerprint);
}

/// Write the canonical payload directly into a Digest, avoiding intermediate
/// String allocation. The layout is typed and length-framed so user strings
/// cannot collide with structural separators.
#[inline]
fn hash_canonical_payload_ref(hasher: &mut Sha256, input: &CacheKeyInputRef<'_>) {
    write_canonical_payload_ref(hasher, input);
}

// ── Cache Manager ───────────────────────────────────────────────────

/// Result of a cache lookup operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheLookup {
    /// Cache hit — artifact data found and integrity verified.
    Hit { data: Vec<u8> },
    /// Cache miss — no entry for this key.
    Miss,
    /// Cache corruption — entry existed but failed integrity check (evicted).
    Corrupted { key: String },
}

/// Unified cache manager combining key generation, backend storage, and
/// integrity verification. Provides the single entry point for cache
/// operations in the dispatch pipeline.
pub struct CacheManager {
    backend: Box<dyn backend::CacheBackend>,
}

impl CacheManager {
    /// Create a cache manager wrapping any `CacheBackend` implementation.
    pub fn new(backend: Box<dyn backend::CacheBackend>) -> Self {
        Self { backend }
    }

    /// Create an in-memory cache manager (ephemeral, no persistence).
    #[must_use]
    pub fn in_memory() -> Self {
        Self::new(Box::new(backend::InMemoryCache::new()))
    }

    /// Create a file-backed cache manager at the given directory.
    #[must_use]
    pub fn file_backed(cache_dir: std::path::PathBuf) -> Self {
        Self::new(Box::new(backend::FileCache::new(cache_dir)))
    }

    /// Create a cache manager with LRU eviction wrapping an in-memory backend.
    #[must_use]
    pub fn in_memory_with_eviction(config: eviction::LruConfig) -> Self {
        Self::new(Box::new(eviction::LruCache::new(
            backend::InMemoryCache::new(),
            config,
        )))
    }

    /// Create a cache manager with TTL + LRU eviction wrapping an in-memory backend.
    #[must_use]
    pub fn in_memory_with_ttl_eviction(config: eviction::TtlLruConfig) -> Self {
        Self::new(Box::new(eviction::TtlLruCache::new(
            backend::InMemoryCache::new(),
            config,
        )))
    }

    /// Look up cached data by key. Verifies integrity on file-backed caches.
    #[must_use]
    pub fn get(&self, key: &CacheKey) -> CacheLookup {
        match self.backend.get(key) {
            Some(artifact) => {
                // Verify integrity.
                if sha256_matches_hex(&artifact.data, &artifact.integrity_sha256_hex) {
                    CacheLookup::Hit {
                        data: artifact.data,
                    }
                } else {
                    CacheLookup::Corrupted {
                        key: key.as_string(),
                    }
                }
            }
            None => CacheLookup::Miss,
        }
    }

    /// Store data under the given key with automatic integrity tagging.
    pub fn put(&mut self, key: &CacheKey, data: Vec<u8>) {
        let integrity_sha256_hex = sha256_hex(&data);
        self.backend.put(
            key,
            backend::CachedArtifact {
                data,
                integrity_sha256_hex,
            },
        );
    }

    /// Remove a single cached entry.
    pub fn evict(&mut self, key: &CacheKey) -> bool {
        self.backend.evict(key)
    }

    /// Return current cache statistics.
    #[must_use]
    pub fn stats(&self) -> backend::CacheStats {
        self.backend.stats()
    }

    /// Remove all cached entries.
    pub fn clear(&mut self) {
        self.backend.clear();
    }

    /// Return cumulative backend put failures hidden by the infallible put API.
    #[must_use]
    pub fn put_failure_count(&self) -> u64 {
        self.backend.put_failure_count()
    }

    /// Return cumulative backend evict failures other than normal cache misses.
    #[must_use]
    pub fn evict_failure_count(&self) -> u64 {
        self.backend.evict_failure_count()
    }

    /// Return cumulative backend clear failures.
    #[must_use]
    pub fn clear_failure_count(&self) -> u64 {
        self.backend.clear_failure_count()
    }
}

pub fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX_LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX_LUT[(byte >> 4) as usize] as char);
        out.push(HEX_LUT[(byte & 0x0f) as usize] as char);
    }
    out
}

fn sha256_matches_hex(data: &[u8], expected_hex: &str) -> bool {
    const HEX_LUT: &[u8; 16] = b"0123456789abcdef";
    const SHA256_HEX_LEN: usize = 64;

    let expected = expected_hex.as_bytes();
    if expected.len() != SHA256_HEX_LEN {
        return false;
    }

    let digest = Sha256::digest(data);
    for (index, byte) in digest.iter().enumerate() {
        let hex_index = index * 2;
        if expected[hex_index] != HEX_LUT[(byte >> 4) as usize]
            || expected[hex_index + 1] != HEX_LUT[(byte & 0x0f) as usize]
        {
            return false;
        }
    }

    true
}

/// Compute SHA-256 hex digest of arbitrary bytes.
pub fn sha256_hex(data: &[u8]) -> String {
    bytes_to_hex(&sha256_bytes(data))
}

/// Compute raw SHA-256 digest bytes.
pub(crate) fn sha256_bytes(data: &[u8]) -> Vec<u8> {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.finalize().to_vec()
}

#[cfg(test)]
mod tests {
    use super::{CacheKey, CacheKeyError, CacheKeyInput, build_cache_key};
    use fj_core::{CompatibilityMode, Jaxpr, Transform};
    use proptest::prelude::*;
    use std::collections::BTreeMap;

    fn empty_jaxpr() -> Jaxpr {
        Jaxpr::new(vec![], vec![], vec![], vec![])
    }

    #[test]
    fn strict_mode_rejects_unknown_features() {
        let input = CacheKeyInput {
            mode: CompatibilityMode::Strict,
            backend: "cpu".to_owned(),
            jaxpr: empty_jaxpr(),
            transform_stack: vec![],
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec!["mystery_field".to_owned()],
        };

        let err = build_cache_key(&input).expect_err("should reject unknown features");
        assert_eq!(
            err,
            CacheKeyError::UnknownIncompatibleFeatures {
                features: vec!["mystery_field".to_owned()],
            }
        );
    }

    #[test]
    fn hardened_mode_accepts_unknown_features() {
        let input = CacheKeyInput {
            mode: CompatibilityMode::Hardened,
            backend: "cpu".to_owned(),
            jaxpr: empty_jaxpr(),
            transform_stack: vec![],
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec!["mystery_field".to_owned()],
        };

        let key = build_cache_key(&input).expect("hardened mode should hash unknown features");
        assert!(key.as_string().starts_with("fjx-"));
    }

    #[test]
    fn cache_key_is_stable_for_identical_inputs() {
        let input = CacheKeyInput {
            mode: CompatibilityMode::Strict,
            backend: "cpu".to_owned(),
            jaxpr: empty_jaxpr(),
            transform_stack: vec![],
            compile_options: BTreeMap::new(),
            custom_hook: Some("hook-a".to_owned()),
            unknown_incompatible_features: vec![],
        };

        let key_a = build_cache_key(&input).expect("key generation should succeed");
        let key_b = build_cache_key(&input).expect("key generation should succeed");
        assert_eq!(key_a, key_b);
    }

    #[test]
    fn cache_key_as_string_preserves_namespace_digest_join() {
        let key = CacheKey {
            namespace: "fjx-test",
            digest_hex: "aa-bb".to_owned(),
        };

        assert_eq!(key.as_string(), "fjx-test-aa-bb");
    }

    #[test]
    fn test_cache_test_log_schema_contract() {
        let fixture_id =
            fj_test_utils::fixture_id_from_json(&("cpu", "strict")).expect("fixture digest");
        let log = fj_test_utils::TestLogV1::unit(
            fj_test_utils::test_id(module_path!(), "test_cache_test_log_schema_contract"),
            fixture_id,
            fj_test_utils::TestMode::Strict,
            fj_test_utils::TestResult::Pass,
        );
        assert_eq!(log.schema_version, fj_test_utils::TEST_LOG_SCHEMA_VERSION);
    }

    fn arb_transform() -> impl Strategy<Value = Transform> {
        prop_oneof![
            Just(Transform::Jit),
            Just(Transform::Grad),
            Just(Transform::Vmap),
        ]
    }

    #[test]
    fn streaming_hash_matches_owned_hash() {
        use super::{CacheKeyInputRef, build_cache_key_ref};
        use fj_core::ProgramSpec;

        // Test with a real program and transforms
        let jaxpr = fj_core::build_program(ProgramSpec::SquarePlusLinear);
        let transforms = vec![Transform::Jit, Transform::Grad];
        let compile_options = BTreeMap::new();
        let unknown: Vec<String> = vec![];

        let owned_input = CacheKeyInput {
            mode: CompatibilityMode::Strict,
            backend: "cpu".to_owned(),
            jaxpr: jaxpr.clone(),
            transform_stack: transforms.clone(),
            compile_options: compile_options.clone(),
            custom_hook: Some("test-hook".to_owned()),
            unknown_incompatible_features: unknown.clone(),
        };

        let ref_input = CacheKeyInputRef {
            mode: CompatibilityMode::Strict,
            backend: "cpu",
            jaxpr: &jaxpr,
            transform_stack: &transforms,
            compile_options: &compile_options,
            custom_hook: Some("test-hook"),
            unknown_incompatible_features: &unknown,
        };

        let owned_key = build_cache_key(&owned_input).expect("owned key should succeed");
        let ref_key = build_cache_key_ref(&ref_input).expect("ref key should succeed");
        assert_eq!(
            owned_key, ref_key,
            "streaming (ref) and owned cache key must produce identical hashes"
        );
    }

    proptest! {
        #![proptest_config(proptest::test_runner::Config::with_cases(
            fj_test_utils::property_test_case_count()
        ))]
        #[test]
        fn prop_cache_key_stability(
            backend in "[a-z]{3,6}",
            transforms in proptest::collection::vec(arb_transform(), 0..3),
        ) {
            let _seed = fj_test_utils::capture_proptest_seed();
            let input = CacheKeyInput {
                mode: CompatibilityMode::Hardened,
                backend,
                jaxpr: empty_jaxpr(),
                transform_stack: transforms,
                compile_options: BTreeMap::new(),
                custom_hook: None,
                unknown_incompatible_features: vec![],
            };
            let key_a = build_cache_key(&input).expect("key gen");
            let key_b = build_cache_key(&input).expect("key gen");
            prop_assert_eq!(key_a, key_b);
        }
    }

    // ── Key Sensitivity: each field change → different key ────────

    fn baseline_input() -> CacheKeyInput {
        CacheKeyInput {
            mode: CompatibilityMode::Strict,
            backend: "cpu".to_owned(),
            jaxpr: empty_jaxpr(),
            transform_stack: vec![Transform::Jit],
            compile_options: BTreeMap::new(),
            custom_hook: Some("hook".to_owned()),
            unknown_incompatible_features: vec![],
        }
    }

    fn key_hex(input: &CacheKeyInput) -> String {
        build_cache_key(input).unwrap().digest_hex
    }

    #[test]
    fn key_sensitivity_mode_change() {
        let mut alt = baseline_input();
        alt.mode = CompatibilityMode::Hardened;
        assert_ne!(key_hex(&baseline_input()), key_hex(&alt));
    }

    #[test]
    fn key_sensitivity_backend_change() {
        let mut alt = baseline_input();
        alt.backend = "gpu".to_owned();
        assert_ne!(key_hex(&baseline_input()), key_hex(&alt));
    }

    #[test]
    fn key_sensitivity_transform_stack_change() {
        let mut alt = baseline_input();
        alt.transform_stack = vec![Transform::Grad];
        assert_ne!(key_hex(&baseline_input()), key_hex(&alt));
    }

    #[test]
    fn key_sensitivity_compile_options_change() {
        let mut alt = baseline_input();
        alt.compile_options
            .insert("opt_level".to_owned(), "3".to_owned());
        assert_ne!(key_hex(&baseline_input()), key_hex(&alt));
    }

    #[test]
    fn key_sensitivity_compile_option_delimiter_collision_regression() {
        let mut embedded_pair = baseline_input();
        embedded_pair
            .compile_options
            .insert("a".to_owned(), "b;c=d".to_owned());
        let mut split_pairs = baseline_input();
        split_pairs
            .compile_options
            .insert("a".to_owned(), "b".to_owned());
        split_pairs
            .compile_options
            .insert("c".to_owned(), "d".to_owned());

        assert_ne!(
            key_hex(&embedded_pair),
            key_hex(&split_pairs),
            "compile option key/value material must be length-framed, not delimiter-joined"
        );
    }

    #[test]
    fn key_sensitivity_warmed_jaxpr_mutations() {
        let mut input = baseline_input();
        input.jaxpr = fj_core::build_program(fj_core::ProgramSpec::Add2);
        let first_key = key_hex(&input);
        input.jaxpr.equations[0].primitive = fj_core::Primitive::Mul;
        assert_ne!(first_key, key_hex(&input));

        let second_key = key_hex(&input);
        input.jaxpr.outvars[0] = input.jaxpr.invars[0];
        assert_ne!(second_key, key_hex(&input));
    }

    #[test]
    fn key_sensitivity_jaxpr_metadata_delimiters() {
        let mut embedded = baseline_input();
        embedded.jaxpr = fj_core::build_program(fj_core::ProgramSpec::Square);
        embedded.jaxpr.equations[0]
            .params
            .insert("a".into(), "b;c=d".into());
        let mut split = baseline_input();
        split.jaxpr = fj_core::build_program(fj_core::ProgramSpec::Square);
        split.jaxpr.equations[0]
            .params
            .insert("a".into(), "b".into());
        split.jaxpr.equations[0]
            .params
            .insert("c".into(), "d".into());
        assert_ne!(key_hex(&embedded), key_hex(&split));

        let mut joined_effect = baseline_input();
        joined_effect.jaxpr.effects = vec!["io,rng".into()];
        let mut split_effect = baseline_input();
        split_effect.jaxpr.effects = vec!["io".into(), "rng".into()];
        assert_ne!(key_hex(&joined_effect), key_hex(&split_effect));
    }

    #[test]
    fn key_sensitivity_custom_hook_change() {
        let mut alt = baseline_input();
        alt.custom_hook = Some("different-hook".to_owned());
        assert_ne!(key_hex(&baseline_input()), key_hex(&alt));
    }

    #[test]
    fn key_sensitivity_custom_hook_none_vs_some() {
        let mut alt = baseline_input();
        alt.custom_hook = None;
        assert_ne!(key_hex(&baseline_input()), key_hex(&alt));
    }

    #[test]
    fn key_sensitivity_custom_hook_none_vs_literal_none() {
        let mut absent = baseline_input();
        absent.custom_hook = None;
        let mut literal = baseline_input();
        literal.custom_hook = Some("none".to_owned());

        assert_ne!(
            key_hex(&absent),
            key_hex(&literal),
            "custom_hook=None must not alias custom_hook=Some(\"none\")"
        );
    }

    #[test]
    fn key_sensitivity_unknown_features_are_length_framed() {
        let mut no_feature = baseline_input();
        no_feature.mode = CompatibilityMode::Hardened;
        no_feature.unknown_incompatible_features = vec![];

        let mut empty_feature = no_feature.clone();
        empty_feature.unknown_incompatible_features = vec![String::new()];

        let mut joined_feature = no_feature.clone();
        joined_feature.unknown_incompatible_features = vec!["a,b".to_owned()];

        let mut split_features = no_feature.clone();
        split_features.unknown_incompatible_features = vec!["a".to_owned(), "b".to_owned()];

        assert_ne!(
            key_hex(&no_feature),
            key_hex(&empty_feature),
            "empty feature list must not alias a single empty-string feature"
        );
        assert_ne!(
            key_hex(&empty_feature),
            key_hex(&split_features),
            "sanity check: fixture variants should differ"
        );
        assert_ne!(
            key_hex(&empty_feature),
            key_hex(&joined_feature),
            "single empty feature must not alias other feature lists"
        );
        assert_ne!(
            key_hex(&joined_feature),
            key_hex(&split_features),
            "unknown feature list material must be length-framed, not comma-joined"
        );
    }

    #[test]
    fn key_sensitivity_jaxpr_change() {
        let mut alt = baseline_input();
        alt.jaxpr = fj_core::build_program(fj_core::ProgramSpec::Add2);
        assert_ne!(key_hex(&baseline_input()), key_hex(&alt));
    }

    // ── Compatibility Matrix Row ────────────────────────────────────

    #[test]
    fn compatibility_matrix_row_format() {
        use super::compatibility_matrix_row;

        let input = CacheKeyInput {
            mode: CompatibilityMode::Strict,
            backend: "cpu".to_owned(),
            jaxpr: empty_jaxpr(),
            transform_stack: vec![],
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        };
        let row = compatibility_matrix_row(&input);
        assert!(row.contains("mode=Strict"));
        assert!(row.contains("backend=cpu"));
        assert!(row.contains("unknown_features="));
    }

    #[test]
    fn compatibility_matrix_row_with_features() {
        use super::compatibility_matrix_row;

        let input = CacheKeyInput {
            mode: CompatibilityMode::Hardened,
            backend: "tpu".to_owned(),
            jaxpr: empty_jaxpr(),
            transform_stack: vec![],
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec!["feat_a".to_owned(), "feat_b".to_owned()],
        };
        let row = compatibility_matrix_row(&input);
        assert!(row.contains("mode=Hardened"));
        assert!(row.contains("backend=tpu"));
        assert!(row.contains("feat_a;feat_b"));
    }

    // ── Property Test: distinct inputs → distinct keys ──────────────

    proptest! {
        #![proptest_config(proptest::test_runner::Config::with_cases(
            fj_test_utils::property_test_case_count()
        ))]
        #[test]
        fn prop_distinct_backends_produce_distinct_keys(
            a in "[a-z]{3,6}",
            b in "[a-z]{3,6}",
        ) {
            let _seed = fj_test_utils::capture_proptest_seed();
            prop_assume!(a != b);
            let input_a = CacheKeyInput {
                mode: CompatibilityMode::Hardened,
                backend: a,
                jaxpr: empty_jaxpr(),
                transform_stack: vec![],
                compile_options: BTreeMap::new(),
                custom_hook: None,
                unknown_incompatible_features: vec![],
            };
            let input_b = CacheKeyInput {
                mode: CompatibilityMode::Hardened,
                backend: b,
                jaxpr: empty_jaxpr(),
                transform_stack: vec![],
                compile_options: BTreeMap::new(),
                custom_hook: None,
                unknown_incompatible_features: vec![],
            };
            let key_a = build_cache_key(&input_a).expect("key gen a");
            let key_b = build_cache_key(&input_b).expect("key gen b");
            prop_assert_ne!(key_a, key_b);
        }
    }

    // ── Persistence Wire Format Integration ─────────────────────────

    #[test]
    fn persistence_round_trip_preserves_data() {
        use super::backend::CachedArtifact;
        use super::persistence::{deserialize, serialize};

        let artifact = CachedArtifact {
            data: b"test_computation_result".to_vec(),
            integrity_sha256_hex: super::sha256_hex(b"test_computation_result"),
        };
        let wire = serialize(&artifact);
        let restored = deserialize(&wire).expect("should deserialize");
        assert_eq!(restored.data, artifact.data);
    }

    // ── CacheManager integration tests ─────────────────────────────

    #[test]
    fn sha256_hex_match_preserves_lowercase_digest_semantics() {
        let digest = super::sha256_hex(b"clean payload");
        assert_eq!(
            digest,
            "0af9d4307c44c5114c1cc33f6b9484940f60e188bd54f686189c82d73ad82df0"
        );
        assert!(super::sha256_matches_hex(b"clean payload", &digest));
        assert!(!super::sha256_matches_hex(
            b"clean payload",
            &digest.to_ascii_uppercase()
        ));

        let short_digest = digest
            .strip_prefix('0')
            .expect("clean payload digest starts with zero");
        assert!(!super::sha256_matches_hex(b"clean payload", short_digest));

        let wrong_digest = format!("1{short_digest}");
        assert!(!super::sha256_matches_hex(b"clean payload", &wrong_digest));
    }

    #[test]
    fn cache_manager_in_memory_hit_miss_cycle() {
        use super::{CacheLookup, CacheManager};

        let mut mgr = CacheManager::in_memory();
        let key = build_cache_key(&CacheKeyInput {
            mode: CompatibilityMode::Strict,
            backend: "cpu".to_owned(),
            jaxpr: empty_jaxpr(),
            transform_stack: vec![],
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .unwrap();

        // Miss on first lookup.
        assert_eq!(mgr.get(&key), CacheLookup::Miss);

        // Store and hit.
        mgr.put(&key, b"cached_result".to_vec());
        assert_eq!(
            mgr.get(&key),
            CacheLookup::Hit {
                data: b"cached_result".to_vec()
            }
        );

        // Evict and miss again.
        assert!(mgr.evict(&key));
        assert_eq!(mgr.get(&key), CacheLookup::Miss);
    }

    #[test]
    fn cache_manager_file_backed_survives_reopen() {
        use super::{CacheLookup, CacheManager};

        let dir =
            std::env::temp_dir().join(format!("fj-cache-mgr-persist-test-{}", std::process::id()));

        let key = build_cache_key(&CacheKeyInput {
            mode: CompatibilityMode::Hardened,
            backend: "cpu".to_owned(),
            jaxpr: empty_jaxpr(),
            transform_stack: vec![Transform::Jit],
            compile_options: BTreeMap::new(),
            custom_hook: None,
            unknown_incompatible_features: vec![],
        })
        .unwrap();

        // Write with first manager instance.
        {
            let mut mgr = CacheManager::file_backed(dir.clone());
            mgr.put(&key, b"persistent_data".to_vec());
        }

        // Read with second manager instance (simulates process restart).
        {
            let mgr = CacheManager::file_backed(dir.clone());
            assert_eq!(
                mgr.get(&key),
                CacheLookup::Hit {
                    data: b"persistent_data".to_vec()
                }
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_manager_eviction_enforces_budget() {
        use super::eviction::LruConfig;
        use super::{CacheLookup, CacheManager};

        let config = LruConfig {
            max_entries: 2,
            max_bytes: 0,
        };
        let mut mgr = CacheManager::in_memory_with_eviction(config);

        let make_key = |s: &str| super::CacheKey {
            namespace: "fjx",
            digest_hex: s.to_owned(),
        };

        mgr.put(&make_key("aaa"), b"first".to_vec());
        mgr.put(&make_key("bbb"), b"second".to_vec());
        mgr.put(&make_key("ccc"), b"third".to_vec());

        // "aaa" should have been evicted (LRU, max 2 entries).
        assert_eq!(mgr.get(&make_key("aaa")), CacheLookup::Miss);
        assert_eq!(mgr.stats().entry_count, 2);
    }

    #[test]
    fn cache_manager_stats_reflect_contents() {
        use super::CacheManager;

        let mut mgr = CacheManager::in_memory();
        assert_eq!(mgr.stats().entry_count, 0);
        assert_eq!(mgr.stats().total_bytes, 0);

        let key = super::CacheKey {
            namespace: "fjx",
            digest_hex: "test123".to_owned(),
        };
        mgr.put(&key, vec![0u8; 100]);
        assert_eq!(mgr.stats().entry_count, 1);
        assert_eq!(mgr.stats().total_bytes, 100);

        mgr.clear();
        assert_eq!(mgr.stats().entry_count, 0);
    }

    // ── Transform Ordering Sensitivity (frankenjax-oy3) ──────────────

    #[test]
    fn key_sensitivity_transform_order_grad_vmap_vs_vmap_grad() {
        let mut gv = baseline_input();
        gv.transform_stack = vec![Transform::Grad, Transform::Vmap];
        let mut vg = baseline_input();
        vg.transform_stack = vec![Transform::Vmap, Transform::Grad];
        assert_ne!(
            key_hex(&gv),
            key_hex(&vg),
            "[Grad,Vmap] and [Vmap,Grad] must produce different cache keys"
        );
    }

    #[test]
    fn key_sensitivity_transform_count_grad_vs_grad_grad() {
        let mut single = baseline_input();
        single.transform_stack = vec![Transform::Grad];
        let mut double = baseline_input();
        double.transform_stack = vec![Transform::Grad, Transform::Grad];
        assert_ne!(
            key_hex(&single),
            key_hex(&double),
            "[Grad] and [Grad,Grad] must produce different cache keys"
        );
    }

    #[test]
    fn key_sensitivity_transform_triple_composition() {
        let mut jvg = baseline_input();
        jvg.transform_stack = vec![Transform::Jit, Transform::Vmap, Transform::Grad];
        let mut jgv = baseline_input();
        jgv.transform_stack = vec![Transform::Jit, Transform::Grad, Transform::Vmap];
        assert_ne!(
            key_hex(&jvg),
            key_hex(&jgv),
            "[Jit,Vmap,Grad] and [Jit,Grad,Vmap] must differ"
        );
    }

    #[test]
    fn key_sensitivity_empty_vs_nonempty_transforms() {
        let mut empty = baseline_input();
        empty.transform_stack = vec![];
        let mut nonempty = baseline_input();
        nonempty.transform_stack = vec![Transform::Jit];
        assert_ne!(
            key_hex(&empty),
            key_hex(&nonempty),
            "[] and [Jit] must produce different keys"
        );
    }

    #[test]
    fn key_sensitivity_different_jaxpr_primitives() {
        let mut add = baseline_input();
        add.jaxpr = fj_core::build_program(fj_core::ProgramSpec::Add2);
        let mut square = baseline_input();
        square.jaxpr = fj_core::build_program(fj_core::ProgramSpec::Square);
        assert_ne!(
            key_hex(&add),
            key_hex(&square),
            "Add2 and Square programs must produce different keys"
        );
    }

    #[test]
    fn key_sensitivity_different_jaxpr_equation_count() {
        let mut one_eq = baseline_input();
        one_eq.jaxpr = fj_core::build_program(fj_core::ProgramSpec::Square);
        let mut multi_eq = baseline_input();
        multi_eq.jaxpr = fj_core::build_program(fj_core::ProgramSpec::SquarePlusLinear);
        assert_ne!(
            key_hex(&one_eq),
            key_hex(&multi_eq),
            "Single-eq and multi-eq Jaxprs must produce different keys"
        );
    }

    #[test]
    fn key_sensitivity_compile_option_values() {
        let mut opt_a = baseline_input();
        opt_a
            .compile_options
            .insert("vmap_in_axes".to_owned(), "0".to_owned());
        let mut opt_b = baseline_input();
        opt_b
            .compile_options
            .insert("vmap_in_axes".to_owned(), "0,0".to_owned());
        assert_ne!(
            key_hex(&opt_a),
            key_hex(&opt_b),
            "Different compile option values must produce different keys"
        );
    }

    #[test]
    fn key_determinism_compile_option_insertion_order() {
        let mut opt_a = baseline_input();
        opt_a
            .compile_options
            .insert("target".to_owned(), "x86_64".to_owned());
        opt_a
            .compile_options
            .insert("opt_level".to_owned(), "3".to_owned());

        let mut opt_b = baseline_input();
        opt_b
            .compile_options
            .insert("opt_level".to_owned(), "3".to_owned());
        opt_b
            .compile_options
            .insert("target".to_owned(), "x86_64".to_owned());

        assert_eq!(
            key_hex(&opt_a),
            key_hex(&opt_b),
            "BTreeMap compile options must make insertion order irrelevant"
        );
    }

    #[test]
    fn cache_manager_file_backed_corrupt_read_is_not_hit() {
        use super::backend::{CacheBackend, FileCache};
        use super::{CacheLookup, CacheManager};

        let dir =
            std::env::temp_dir().join(format!("fj-cache-mgr-corrupt-read-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let key = build_cache_key(&baseline_input()).unwrap();

        {
            let mut cache = FileCache::new(dir.clone());
            cache.put(
                &key,
                super::backend::CachedArtifact {
                    data: b"clean payload".to_vec(),
                    integrity_sha256_hex: super::sha256_hex(b"clean payload"),
                },
            );
            let path = cache.path_for(&key);
            let mut bytes = std::fs::read(&path).expect("cache file should exist");
            bytes[8] ^= 0xff;
            std::fs::write(&path, bytes).expect("cache file should be writable");
        }

        let manager = CacheManager::file_backed(dir.clone());
        assert!(
            matches!(manager.get(&key), CacheLookup::Corrupted { .. }),
            "corrupt serialized file cache entry must not be accepted as a hit"
        );
        assert_eq!(
            manager.get(&key),
            CacheLookup::Miss,
            "corrupt serialized file cache entry should be evicted after the corrupt read"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_manager_file_backed_failed_write_stays_miss() {
        use super::{CacheLookup, CacheManager};

        let parent_file = std::env::temp_dir().join(format!(
            "fj-cache-missing-write-file-{}",
            std::process::id()
        ));
        std::fs::write(&parent_file, b"not a directory").expect("parent marker should write");
        let missing_dir = parent_file.join("cache");
        let key = build_cache_key(&baseline_input()).unwrap();

        let mut manager = CacheManager::file_backed(missing_dir);
        assert_eq!(manager.put_failure_count(), 0);
        assert_eq!(manager.evict_failure_count(), 0);
        assert_eq!(manager.clear_failure_count(), 0);

        manager.put(&key, b"should not be stored".to_vec());
        assert_eq!(
            manager.get(&key),
            CacheLookup::Miss,
            "failed file cache writes must not become readable stale hits"
        );
        assert_eq!(
            manager.put_failure_count(),
            1,
            "CacheManager must expose file-backed put failures"
        );
        assert_eq!(manager.evict_failure_count(), 0);
        assert_eq!(manager.clear_failure_count(), 0);

        let _ = std::fs::remove_file(&parent_file);
    }

    #[test]
    fn cache_manager_file_backed_clear_failure_counter_surfaces_backend_failure() {
        use super::CacheManager;

        let parent_file =
            std::env::temp_dir().join(format!("fj-cache-clear-file-{}", std::process::id()));
        std::fs::write(&parent_file, b"not a directory").expect("parent marker should write");
        let missing_dir = parent_file.join("cache");

        let mut manager = CacheManager::file_backed(missing_dir);
        assert_eq!(manager.clear_failure_count(), 0);

        manager.clear();
        assert_eq!(
            manager.clear_failure_count(),
            1,
            "CacheManager must expose file-backed clear failures"
        );
        assert_eq!(manager.put_failure_count(), 0);
        assert_eq!(manager.evict_failure_count(), 0);

        let _ = std::fs::remove_file(&parent_file);
    }

    #[test]
    fn cache_manager_file_backed_evict_failure_counter_surfaces_backend_failure() {
        use super::CacheManager;

        let parent_file =
            std::env::temp_dir().join(format!("fj-cache-evict-file-{}", std::process::id()));
        std::fs::write(&parent_file, b"not a directory").expect("parent marker should write");
        let missing_dir = parent_file.join("cache");
        let key = build_cache_key(&baseline_input()).unwrap();

        let mut manager = CacheManager::file_backed(missing_dir);
        assert_eq!(manager.evict_failure_count(), 0);

        assert!(
            !manager.evict(&key),
            "failed evict still reports that no entry was removed"
        );
        assert_eq!(
            manager.evict_failure_count(),
            1,
            "CacheManager must expose file-backed evict failures"
        );
        assert_eq!(manager.put_failure_count(), 0);
        assert_eq!(manager.clear_failure_count(), 0);

        let _ = std::fs::remove_file(&parent_file);
    }

    #[test]
    fn cache_manager_lru_file_backed_put_failure_counter_surfaces_backend_failure() {
        use super::backend::FileCache;
        use super::eviction::{LruCache, LruConfig};
        use super::{CacheLookup, CacheManager};

        let parent_file =
            std::env::temp_dir().join(format!("fj-cache-lru-manager-file-{}", std::process::id()));
        std::fs::write(&parent_file, b"not a directory").expect("parent marker should write");
        let missing_dir = parent_file.join("cache");
        let key = build_cache_key(&baseline_input()).unwrap();

        let mut manager = CacheManager::new(Box::new(LruCache::new(
            FileCache::new(missing_dir),
            LruConfig::default(),
        )));
        assert_eq!(manager.put_failure_count(), 0);

        manager.put(&key, b"should not be stored".to_vec());
        assert_eq!(
            manager.get(&key),
            CacheLookup::Miss,
            "failed LRU file-cache writes must not become readable hits"
        );
        assert_eq!(
            manager.put_failure_count(),
            1,
            "CacheManager must expose put failures through LruCache"
        );
        assert_eq!(manager.evict_failure_count(), 0);
        assert_eq!(manager.clear_failure_count(), 0);

        let _ = std::fs::remove_file(&parent_file);
    }

    #[test]
    fn cache_manager_lru_file_backed_clear_failure_counter_surfaces_backend_failure() {
        use super::CacheManager;
        use super::backend::FileCache;
        use super::eviction::{LruCache, LruConfig};

        let parent_file =
            std::env::temp_dir().join(format!("fj-cache-lru-clear-file-{}", std::process::id()));
        std::fs::write(&parent_file, b"not a directory").expect("parent marker should write");
        let missing_dir = parent_file.join("cache");

        let mut manager = CacheManager::new(Box::new(LruCache::new(
            FileCache::new(missing_dir),
            LruConfig::default(),
        )));
        assert_eq!(manager.clear_failure_count(), 0);

        manager.clear();
        assert_eq!(
            manager.clear_failure_count(),
            1,
            "CacheManager must expose clear failures through LruCache"
        );
        assert_eq!(manager.put_failure_count(), 0);
        assert_eq!(manager.evict_failure_count(), 0);

        let _ = std::fs::remove_file(&parent_file);
    }

    #[test]
    fn cache_manager_lru_file_backed_evict_failure_counter_surfaces_backend_failure() {
        use super::CacheManager;
        use super::backend::FileCache;
        use super::eviction::{LruCache, LruConfig};

        let parent_file =
            std::env::temp_dir().join(format!("fj-cache-lru-evict-file-{}", std::process::id()));
        std::fs::write(&parent_file, b"not a directory").expect("parent marker should write");
        let missing_dir = parent_file.join("cache");
        let key = build_cache_key(&baseline_input()).unwrap();

        let mut manager = CacheManager::new(Box::new(LruCache::new(
            FileCache::new(missing_dir),
            LruConfig::default(),
        )));
        assert_eq!(manager.evict_failure_count(), 0);

        assert!(
            !manager.evict(&key),
            "failed LRU evict still reports that no entry was removed"
        );
        assert_eq!(
            manager.evict_failure_count(),
            1,
            "CacheManager must expose evict failures through LruCache"
        );
        assert_eq!(manager.put_failure_count(), 0);
        assert_eq!(manager.clear_failure_count(), 0);

        let _ = std::fs::remove_file(&parent_file);
    }

    #[test]
    fn cache_manager_ttl_file_backed_put_failure_counter_surfaces_backend_failure() {
        use super::backend::FileCache;
        use super::eviction::{TtlLruCache, TtlLruConfig};
        use super::{CacheLookup, CacheManager};

        let parent_file =
            std::env::temp_dir().join(format!("fj-cache-ttl-manager-file-{}", std::process::id()));
        std::fs::write(&parent_file, b"not a directory").expect("parent marker should write");
        let missing_dir = parent_file.join("cache");
        let key = build_cache_key(&baseline_input()).unwrap();

        let mut manager = CacheManager::new(Box::new(TtlLruCache::new(
            FileCache::new(missing_dir),
            TtlLruConfig::default(),
        )));
        assert_eq!(manager.put_failure_count(), 0);

        manager.put(&key, b"should not be stored".to_vec());
        assert_eq!(
            manager.get(&key),
            CacheLookup::Miss,
            "failed TTL file-cache writes must not become readable hits"
        );
        assert_eq!(
            manager.put_failure_count(),
            1,
            "CacheManager must expose put failures through TtlLruCache"
        );
        assert_eq!(manager.evict_failure_count(), 0);
        assert_eq!(manager.clear_failure_count(), 0);

        let _ = std::fs::remove_file(&parent_file);
    }

    #[test]
    fn cache_manager_ttl_file_backed_clear_failure_counter_surfaces_backend_failure() {
        use super::CacheManager;
        use super::backend::FileCache;
        use super::eviction::{TtlLruCache, TtlLruConfig};

        let parent_file =
            std::env::temp_dir().join(format!("fj-cache-ttl-clear-file-{}", std::process::id()));
        std::fs::write(&parent_file, b"not a directory").expect("parent marker should write");
        let missing_dir = parent_file.join("cache");

        let mut manager = CacheManager::new(Box::new(TtlLruCache::new(
            FileCache::new(missing_dir),
            TtlLruConfig::default(),
        )));
        assert_eq!(manager.clear_failure_count(), 0);

        manager.clear();
        assert_eq!(
            manager.clear_failure_count(),
            1,
            "CacheManager must expose clear failures through TtlLruCache"
        );
        assert_eq!(manager.put_failure_count(), 0);
        assert_eq!(manager.evict_failure_count(), 0);

        let _ = std::fs::remove_file(&parent_file);
    }

    #[test]
    fn cache_manager_ttl_file_backed_evict_failure_counter_surfaces_backend_failure() {
        use super::CacheManager;
        use super::backend::FileCache;
        use super::eviction::{TtlLruCache, TtlLruConfig};

        let parent_file =
            std::env::temp_dir().join(format!("fj-cache-ttl-evict-file-{}", std::process::id()));
        std::fs::write(&parent_file, b"not a directory").expect("parent marker should write");
        let missing_dir = parent_file.join("cache");
        let key = build_cache_key(&baseline_input()).unwrap();

        let mut manager = CacheManager::new(Box::new(TtlLruCache::new(
            FileCache::new(missing_dir),
            TtlLruConfig::default(),
        )));
        assert_eq!(manager.evict_failure_count(), 0);

        assert!(
            !manager.evict(&key),
            "failed TTL evict still reports that no entry was removed"
        );
        assert_eq!(
            manager.evict_failure_count(),
            1,
            "CacheManager must expose evict failures through TtlLruCache"
        );
        assert_eq!(manager.put_failure_count(), 0);
        assert_eq!(manager.clear_failure_count(), 0);

        let _ = std::fs::remove_file(&parent_file);
    }

    #[test]
    fn key_determinism_multiple_calls() {
        let input = baseline_input();
        let keys: Vec<String> = (0..10).map(|_| key_hex(&input)).collect();
        for (i, k) in keys.iter().enumerate().skip(1) {
            assert_eq!(
                &keys[0], k,
                "Cache key must be deterministic (call 0 vs {i})"
            );
        }
    }

    #[test]
    fn key_namespace_is_current_cache_version() {
        let key = build_cache_key(&baseline_input()).unwrap();
        assert_eq!(key.namespace, super::CACHE_KEY_NAMESPACE);
        assert!(
            key.as_string().starts_with("fjx-"),
            "key string should start with 'fjx-'"
        );
    }

    #[test]
    fn key_digest_is_valid_hex() {
        let key = build_cache_key(&baseline_input()).unwrap();
        assert_eq!(key.digest_hex.len(), 64, "SHA-256 hex should be 64 chars");
        assert!(
            key.digest_hex.chars().all(|c| c.is_ascii_hexdigit()),
            "digest should be valid hex"
        );
    }

    #[derive(Default)]
    struct VecSink(Vec<u8>);

    impl super::CachePayloadSink for VecSink {
        fn write_bytes(&mut self, bytes: &[u8]) {
            self.0.extend_from_slice(bytes);
        }
    }

    #[test]
    fn write_usize_decimal_matches_standard_decimal_boundaries() {
        for value in [0_usize, 1, 9, 10, 42, 99, 100, 999, usize::MAX] {
            let mut sink = VecSink::default();
            super::write_usize_decimal(&mut sink, value);
            assert_eq!(sink.0, value.to_string().as_bytes());
        }
    }
}
