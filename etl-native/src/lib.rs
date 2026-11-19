//! `etl-native` — Phase C of the ETL organelle integration programme
//! (INTEGRATION-NOTE.md §7): the 18 REBUILD units, implemented natively
//! on organelle-host with real HostRef handles.
//!
//! Every unit is a real implementation of what its stub only pretended
//! to do — no placeholders, no fabricated values. Write
//! ops declare `MutationClass::Write` + capability `etl.write` and
//! are enforced by the host; write paths go through
//! `host.approve_write_path` before any write happens.
//!
//! | WO | Codon | Organelle | What the rebuild really does |
//! |----|-------|-----------|------------------------------|
//! | 064 | cx | CrossChunkContext | boundary entities / split words / continued sentences over ordered chunks |
//! | 080 | en | EntityNormalization | NFC + case-fold + entity_id union + frequency canonical |
//! | 085 | rm | ReversibleMerges | hash-chained JSONL merge journal with real undo |
//! | 093 | tp | TripleProvenance | strict provenance metadata parser + completeness check |
//! | 095 | gc | GraphConsistencyTests | duplicates, cycles, contradictions, components, dangling provenance |
//! | 105 | va | VectorAdapter | real sqlite-vec probe + vector store + cosine search |
//! | 107 | re | RetrievalEvaluation | real top-k retrieval scoring (P/R/MRR/nDCG) |
//! | 117 | br | BatchReplay | verified receipt-chain replay into the kv store |
//! | 125 | wm | WalManagement | live WAL status + bound-enforced checkpointing |
//! | 127 | mt | Metrics | metrics read from the real store |
//! | 133 | ac | AccessControlPropagation | policy enforcement against the caller context |
//! | 135 | sc | SignedCheckpoints | real Merkle tree + Ed25519 via pl wsign |
//! | 143 | rs | RestoreCommand | rusqlite backup-API restore, verified before/after |
//! | 145 | ro | RecoveryObjectives | strict RPO/RTO grammar parser |
//! | 159 | ee | EndToEndAcceptanceTest | real pipeline run composed over the host + DB verification |
//! | 161 | ps | PipelineStatusCommand | live status read from the real store |
//! | 176 | tr | TimelineReconciliation | typed dedupe + span merging across exports |
//! | 178 | tq | ChronologicalTemporalQa | strict timestamp parsing + temporal checks |

pub mod common;
pub mod merkle;
pub mod store;
pub mod wo064;
pub mod wo080;
pub mod wo085;
pub mod wo093;
pub mod wo095;
pub mod wo105;
pub mod wo107;
pub mod wo117;
pub mod wo125;
pub mod wo127;
pub mod wo133;
pub mod wo135;
pub mod wo143;
pub mod wo145;
pub mod wo159;
pub mod wo161;
pub mod wo176;
pub mod wo178;

pub use common::CAP_ETL_WRITE;
pub use wo064::CrossChunkContext;
pub use wo080::EntityNormalization;
pub use wo085::ReversibleMerges;
pub use wo093::TripleProvenance;
pub use wo095::GraphConsistencyTests;
pub use wo105::VectorAdapter;
pub use wo107::RetrievalEvaluation;
pub use wo117::BatchReplay;
pub use wo125::WalManagement;
pub use wo127::Metrics;
pub use wo133::AccessControlPropagation;
pub use wo135::SignedCheckpoints;
pub use wo143::RestoreCommand;
pub use wo145::RecoveryObjectives;
pub use wo159::EndToEndAcceptanceTest;
pub use wo161::PipelineStatusCommand;
pub use wo176::TimelineReconciliation;
pub use wo178::ChronologicalTemporalQa;

use organelle_host::Host;
use std::path::Path;
use std::sync::Arc;

/// All 18 codons, in WO order.
pub const CODONS: [&str; 18] = [
    "cx", "en", "rm", "tp", "gc", "va", "re", "br", "wm", "mt", "ac", "sc", "rs", "ro", "ee",
    "ps", "tr", "tq",
];

/// Register all 18 native organelles on the host, rooted at
/// `store_dir` (which must sit under one of the host's write roots).
/// Returns the registered codons, in WO order.
pub fn register_all(host: &Arc<Host>, store_dir: &Path) -> Result<Vec<String>, String> {
    let dir = store_dir.to_path_buf();
    let organelles: Vec<Arc<dyn organelle_host::Organelle>> = vec![
        Arc::new(CrossChunkContext),
        Arc::new(EntityNormalization),
        Arc::new(ReversibleMerges::new(dir.clone())),
        Arc::new(TripleProvenance),
        Arc::new(GraphConsistencyTests),
        Arc::new(VectorAdapter::new(dir.clone())),
        Arc::new(RetrievalEvaluation::new(dir.clone())),
        Arc::new(BatchReplay::new(dir.clone())),
        Arc::new(WalManagement::new(dir.clone())),
        Arc::new(Metrics::new(dir.clone())),
        Arc::new(AccessControlPropagation::new(dir.clone())),
        Arc::new(SignedCheckpoints::new(dir.clone())),
        Arc::new(RestoreCommand::new(dir.clone())),
        Arc::new(RecoveryObjectives),
        Arc::new(EndToEndAcceptanceTest::new(dir.clone())),
        Arc::new(PipelineStatusCommand::new(dir.clone())),
        Arc::new(TimelineReconciliation),
        Arc::new(ChronologicalTemporalQa),
    ];
    for o in &organelles {
        host.register(o.clone()).map_err(|e| {
            format!(
                "register {} failed: {}",
                o.manifest().codon,
                e.iter()
                    .map(|x| format!("{}: {}", x.field, x.message))
                    .collect::<Vec<_>>()
                    .join("; ")
            )
        })?;
    }
    Ok(CODONS.iter().map(|c| c.to_string()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::test_support::*;

    #[test]
    fn all_eighteen_register_and_list() {
        let (host, dir) = test_host("lib-reg");
        let codons = register_all(&host, &dir).expect("register_all");
        assert_eq!(codons.len(), 18);
        assert_eq!(codons, CODONS.iter().map(|c| c.to_string()).collect::<Vec<_>>());
        let manifests = host.list_manifests();
        for c in CODONS {
            assert!(
                manifests.iter().any(|m| m.codon == c),
                "codon {c} registered"
            );
            let m = manifests.iter().find(|m| m.codon == c).unwrap();
            assert_manifest_valid(m);
        }
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
    }

    #[test]
    fn every_write_op_declares_capability() {
        // Fail-closed audit: no Write contract anywhere in the crate
        // may lack its required capability.
        let (host, dir) = test_host("lib-audit");
        register_all(&host, &dir).expect("register_all");
        for m in host.list_manifests() {
            for c in &m.contracts {
                let (mc, cap) = m.authority_for(&c.op);
                if mc != organelle_manifest::MutationClass::ReadOnly {
                    assert!(
                        cap.is_some(),
                        "{}.{} is {:?} with no capability",
                        m.codon,
                        c.op,
                        mc
                    );
                }
            }
        }
        cleanup(&dir);
    }
}
