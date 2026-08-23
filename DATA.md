# Public data contract

Large datasets are not stored in this public Git repository. Users must obtain or construct data they are authorized to use and place files at the exact relative paths below.

| Relative path | Role | Size (bytes) | SHA-256 of the validated private working copy |
|---|---|---:|---|
| data/real6_near300_per_class_sg_verified_deduplicated.csv | 1,742 labeled real samples | 2893106 | e2740b4c20b82357f1acc1f67230fa3972fa9ee624ad1e5073cbfb8c324a8265 |
| data/simulated_insar_20000_physics_v3_raw.csv | 20,000 raw simulated samples | 55637476 | f9952ce0c12ddd221caa3cd8b65a5e726a7bdc2691e36a2be12d6c67be42ba84 |
| data/SG_simulated_insar_20000_physics_v3.csv | 20,000 SG simulated samples | 33250699 | a65732273afd0a6815a78a0c98bcd1205f24ff5daefd5a70312fdd96cd3f19b2 |
| data/Filtered_subsidence_candidates_pre_sg_755780.csv | 755,780 filtered pre-SG monitoring points | 968507967 | 5096ccaeb2eb19446cf55f708bcafb9a8380f0fb402b9f7632b10490a355d58f |
| data/SG_Filtered_subsidence_candidates_full_755780.csv | 755,780 SG monitoring points | 1132551338 | 2163d28f1db058c4a3d10895e0e03a2ddffc38c235d3529a982cb7444fed519e |

The hashes are provided only for audit comparison; the corresponding large files are not published here.

Full-area inference additionally requires results/04_m1_m4/fraction_1.00_M4.pth. Training scripts can regenerate checkpoints when the required datasets are available.

Compact counts, audit JSON files, experiment summaries, and paper-figure source tables are included in the repository.
