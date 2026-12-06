# Integrated PEST evidence

All inputs are local and checked against data/external_sources_manifest.json. No web access or PDF parsing is required.

Political: the official EC AFIR snapshot documents an EU regulation case. IEA tracker policy allocations and country summaries describe reported government commitments, not annual payments. The tracker page was updated in September 2024; downloading it in 2026 does not refresh policy status. Missing charging records do not mean zero support. Policy IDs, parent references and original source rows are retained for overlap review.

Economic: IEA EV demand indicators and Eurostat non-household electricity prices provide demand and input-cost context. The selected common definition is EUR/kWh, band IC (500-1999 MWh annually), excluding VAT and other recoverable taxes and levies. This is not an operator-specific tariff, a retail charging price or a profit measure. All seven bands, tax treatments, currencies, missing values and source flags are retained in electricity_prices_all.csv.

Social: social_time_series.csv contains 42 published survey observations, with population, survey period, question, report URL and page. USA purchase consideration covers 2021-2026; England visibility, proximity and concerns cover 2021-2023. These populations and questions must not be pooled. June and December 2021 baselines differ by question. Later England waves are excluded because of a methodology break. Changes are percentage points; no significance test or interpolation is added. IEA adoption and infrastructure ratios remain explicitly labelled proxies.

Technological: IEA public charger power mix and estimated capacity per EV describe deployment, not patent quality or measured utilization. Historical observations and scenario projections are separate. EV totals are not added to BEV/PHEV components, nor regions to countries.

Use pest_matrix.csv for the latest dated observations and limitations, the source-specific CSVs for full time series, and pest_run_manifest.json for provenance. The seven figures use exported data. Source dates differ and cannot establish causal explanations of patent trends. PATSTAT incomplete years are independent of the observation windows of these external sources. Original report links and checksums accompany the verified social transcription; PDFs are not runtime inputs.
