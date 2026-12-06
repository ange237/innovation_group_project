# Step 2: competition and screening

Read the core outputs listed in step2_run_manifest.json; unlisted old files must
not be mixed with the revised results. Applicant names come from Step 0 (src/harmonise.py).

1. q1_concentration_annual: the primary view is fractional CR4 and HHI (0-1).
Each named family contributes one total credit; full counting is a sensitivity
check with a different denominator. CR4 leaders change yearly (q1_cr4_leaders).
This is patent-activity concentration among observed labels, not market power.
Residual aliases and ownership changes require review before consolidation claims.
Coverage is recorded in sector_participation_annual. Do not apply market HHI cutoffs.

2. sector_participation_annual: new means first observed in the sector dataset,
not newly founded or first-ever patenting worldwide. The first year is censored.
Entrant-family share counts unique named families and can include incumbents on
the same family; it is not an exclusive entrant credit share. q2_inactivity_3y
requires three complete follow-up years and measures inactivity, not firm exit.
Applicants on later PI family members retain the original family origin date;
first observation is therefore retrospective, not a real-time entry signal.

3. q3_subfield_growth: compare annual mean frequencies in the two disjoint periods.
relative_growth_index = subfield growth factor / whole-sector growth factor;
above 1 means faster than the sector. share_change_pp uses all sector families,
including uncoded/unnamed ones. Overlapping CPC incidences do not sum to 100%.
Zero-base growth is undefined; small bases are flagged, not promoted as leaders.
Code labels can be supplied via step2.subfield_labels after checking definitions.
CPC reclassification and coverage can change measured trajectories.

4. q2_applicant_summary adds equal-period actor growth, fractional share changes,
repeat activity and recent growing-subfield exposure. Recent/lifetime share is
not used as growth. q3_specialization_rta uses the same recent window as screening;
RTA >1 means relative technical focus, not quality. Coverage and support flags are
included; the heatmap leaves unsupported applicant portfolios blank.

5. q4_player_screening lists the firms scored in Steps 3-4, chosen by two rules fixed
before any score (config/sector.yaml, step2); no firm is added by hand. Eligible:
recorded COMPANY names with >=10 recent families, >=2 active recent years and
activity in the last three complete years. Present weight: the 15 eligible firms
with the most families in the Step 3 window (2012-2019, at least 10; tutorial 40,
3.2). Emerging: the 15 eligible firms with the largest sector-share gains and
supported RTA >=1 in a growing subfield. The client takes no place on either list
and is added as the benchmark. screening_reason says why each firm is there;
q4_screening_sensitivity shows who would be scored with lists of 10 or 20.
These are transparent screening rules, not a present/future score or a purchase
recommendation. Every identity requires review; related companies stay distinct
unless src/harmonise.py merges them. Unknown/mixed types stay in the full actor table.
Countries are not supplied by the applicant handoff and are explicitly unavailable;
never interpret a first observation as a verified start-up or infer nationality.

PEST: pest/pest_matrix.csv uses the supplied local IEA workbook for numerical
observations and a hash-checked official EU policy snapshot when available.
No PDF extraction, online download or unverified source search is performed.
The social block includes verified population survey series as well as IEA proxies.
Political context includes reported public commitments and an EU regulation case;
coverage is not a comprehensive account of policies in every jurisdiction.
Current macro context does not causally explain historical patent counts.

Complete-year inference ends at the shared last complete year; time figures retain
and shade later years. Step 1 remains the source of sector growth and geography.
Additional PV/wind comparison is opt-in with run_additional_field_comparison: true.
The exploratory appendix is opt-in with run_exploratory_appendix: true; SDG also
requires run_sdg_analysis: true. Family name co-occurrence is not a partner network
and is deliberately not exported as evidence of collaboration by the main run.
