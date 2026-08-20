# ==========================================================================
# Phase 3g -- Frozen-AL Diagnostic: isolating whether AL-set churn (not
# lambda) is what's capping combined CM UPOS at ~63% vs Contrastive-alone's
# 79.35%.
#
# Two variants, both using the SAME train_combined() / model / data loaders
# as phase3f -- only the AL update rule changes.
#
#   Variant A (freeze_labelled_after):
#       AL queries and grows the labelled set as normal up to round
#       FREEZE_ROUND, then the labelled set is frozen -- no more new
#       queries. Contrastive loss keeps running on the full cssl_loader as
#       usual. If CM UPOS recovers toward 79%, the parsing loss's shifting
#       target (Hypothesis 1) is the cause.
#
#   Variant B (decouple_cssl_from_al):
#       AL keeps growing the labelled set every round as in phase3f
#       (parsing loss unaffected), but this isn't needed since cssl_loader
#       already draws from the full unlabelled pool independent of AL
#       state in your phase3d/3f code -- included here only as a sanity
#       check flag in case that assumption doesn't hold in phase3d.
#
# Run this against the best lambda from phase3f: v2_current = 0.00588
# ==========================================================================

import random
import numpy as np
import torch
from torch.optim import Adam

# ---- Diagnostic knobs ----
FREEZE_ROUND = 4          # round after which the labelled set stops growing
                           # (try 3, 4, 6 -- sweep this if round 4 is inconclusive)
BEST_LAMBDA = 0.00588      # v2_current, best from phase3f sweep
N_DIAGNOSTIC_RUNS = 3      # match phase3d's N_RUNS=3 for a real seeded result


def run_frozen_al_variant(freeze_round, lam_value, run_seed):
    """One seeded run of the combined loop with the labelled set frozen
    after `freeze_round`. Everything else matches phase3f's inner loop."""
    random.seed(run_seed); np.random.seed(run_seed); torch.manual_seed(run_seed)

    model = TamilAnnotatorCSSL(
        char_vocab_size=len(char2id), word_vocab_size=len(word2id),
        num_upos=len(upos2id), num_deprel=len(deprel2id),
        num_feats=len(feat2id), num_lemmas=len(lemma2id),
        char_embed_dim=CHAR_EMBED_DIM, char_filters=CHAR_CNN_FILTERS,
        char_kernels=CHAR_KERNEL_SIZES, word_embed_dim=WORD_EMBED_DIM,
        lstm_hidden=LSTM_HIDDEN, lstm_layers=LSTM_LAYERS, dropout=DROPOUT,
    ).to(DEVICE)

    optimizer = Adam(model.parameters(), lr=LR)

    run_pool = list(range(len(pool_items)))
    random.shuffle(run_pool)
    labelled = set(run_pool[:INITIAL_POOL])
    unlabelled = set(run_pool[INITIAL_POOL:])

    curve = []
    frozen = False

    for al_round in range(MAX_ROUNDS + 1):

        # --- the only change from phase3f: stop querying after freeze_round ---
        if al_round == freeze_round:
            frozen = True
            print(f"    [round {al_round}] freezing labelled set at "
                  f"{len(labelled)} items -- no further AL queries")

        current_items = [pool_items[i] for i in labelled]
        round_lam = 0.0 if al_round < DELAY_ROUNDS else lam_value

        train_combined(model, current_items, cssl_loader, epochs=EPOCHS_PER_ROUND,
                        optimizer=optimizer, lam=round_lam)

        pure_metrics = evaluate_model(model, test_loader)
        cm_metrics = evaluate_model(model, codemix_test_loader) if codemix_test is not None else None

        curve.append({
            'round': al_round,
            'frozen': frozen,
            'pure_upos': pure_metrics['upos'],
            'pure_deprel': pure_metrics['deprel'],
            'cm_upos': cm_metrics['upos'] if cm_metrics else None,
            'cm_deprel': cm_metrics['deprel'] if cm_metrics else None,
        })

        # --- AL querying step: SKIPPED once frozen ---
        if not frozen and unlabelled:
            query_ids = crf_least_confidence_query(model, pool_items, unlabelled,
                                                     n=QUERY_SIZE)
            labelled |= set(query_ids)
            unlabelled -= set(query_ids)

    return curve


# ---- Run the diagnostic: N seeded runs, frozen vs unfrozen (phase3f) baseline ----
diagnostic_results = {'frozen': [], 'unfrozen_baseline': []}

for run in range(N_DIAGNOSTIC_RUNS):
    run_seed = SEED + run * 100

    print(f"\n{'='*70}\nFROZEN-AL run {run+1}/{N_DIAGNOSTIC_RUNS} "
          f"(freeze_round={FREEZE_ROUND}, lambda={BEST_LAMBDA:.5f})\n{'='*70}")
    frozen_curve = run_frozen_al_variant(FREEZE_ROUND, BEST_LAMBDA, run_seed)
    diagnostic_results['frozen'].append(frozen_curve)

    print(f"\n{'='*70}\nUNFROZEN baseline run {run+1}/{N_DIAGNOSTIC_RUNS} "
          f"(same lambda, normal AL growth)\n{'='*70}")
    baseline_curve = run_frozen_al_variant(MAX_ROUNDS + 1, BEST_LAMBDA, run_seed)  # never freezes
    diagnostic_results['unfrozen_baseline'].append(baseline_curve)

# ---- Compare final-round CM UPOS: frozen vs unfrozen, mean +/- std ----
final_frozen_cm = [c[-1]['cm_upos'] for c in diagnostic_results['frozen']]
final_unfrozen_cm = [c[-1]['cm_upos'] for c in diagnostic_results['unfrozen_baseline']]

print(f"\n{'='*70}\nRESULT\n{'='*70}")
print(f"Frozen (round {FREEZE_ROUND}+):   CM UPOS = "
      f"{np.mean(final_frozen_cm):.2f}% +/- {np.std(final_frozen_cm):.2f}")
print(f"Unfrozen (normal AL):     CM UPOS = "
      f"{np.mean(final_unfrozen_cm):.2f}% +/- {np.std(final_unfrozen_cm):.2f}")
print(f"Contrastive-alone target: CM UPOS = 79.35%")
print()
print("If frozen CM UPOS is meaningfully closer to 79.35% than unfrozen,")
print("that confirms Hypothesis 1: AL-set churn (not lambda) is capping")
print("combined performance. If frozen and unfrozen land close together,")
print("the bottleneck is elsewhere -- look at the loss interaction itself")
print("(e.g. gradient conflict between l_parse and l_cssl at the shared")
print("encoder layers) rather than the AL protocol.")
