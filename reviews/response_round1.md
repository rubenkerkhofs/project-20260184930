# Response to the reviewers

**Manuscript:** The criticality of supply chains in modelling impact and adaptation mechanisms for extreme weather events

> **Note for the authors (remove before sending).** The main text reports medium (25-year) protection; the
> adaptation experiments and robustness checks use 5-year protection. Numbers are from
> `results/tables/numbers.tex`. Items marked **[AUTHORS]** need your input.
> Section numbers refer to the revised manuscript (main text) and the Supplementary Information (S1–S5).

We thank both reviewers for their careful reading and constructive comments. The revision changes the model,
the measurement of the supply-chain loss and the presentation. We summarise the main changes first and then
respond point by point.

## Summary of the main changes

1. **Supply-chain loss measured as a counterfactual.** Every experiment is now repeated on the same random
   seeds, and so on the same hazard events, without supply-chain links. The supply-chain loss is the
   difference. A third run without rail disruptions separates the part that runs through rail transport
   (Methods; SI S2.6). The submitted estimate of "about half" of the losses was based on the shocks the model
   labelled as upstream or downstream; the revised estimate compares paired runs with and without links. With
   the counterfactual and current (25-year) flood protection, supply chains account for 28% of the mean loss under
   SSP5-8.5 and 59% in the present climate, and for a slightly larger share of the worst 5% of runs. We have revised the title,
   abstract, results and discussion accordingly. **[AUTHORS: confirm the title still fits; see the C1–C5 TODO.]**
2. **Behavioural rules backed by data, with substitution.** Plants now shift orders to suppliers with spare
   capacity, domestic coal grades substitute for each other, and plants that run short add backup suppliers.
   Plant coal stocks follow the Central Electricity Authority's daily coal stock reports, demand and mine output
   follow the Ministry of Coal's monthly profiles, and coal travels by rail with route-based transit times,
   monsoon delays and flood and cyclone closures (Methods; SI S2, Table S2).
3. **Robustness of the conclusions.** We test the five conclusions of the paper under 59 variants of the model's
   assumptions, each changing one rule, and on four ensembles of 100 alternative supply-chain networks. Each
   comparison is paired run by run, with bootstrap intervals (SI S5).
4. **Calibration and validation.** The model is compared with observed monthly coal flows, plant coal stocks,
   flood timing, cyclone rates, the documented split between capital damage and lost output, cyclone downtime at
   specific assets, and the cyclones Hudhud (2014) and Fani (2019) (Methods; SI S4).
5. **Hazards and vulnerability.** River floods use the GIRI maps (2051–2100 for the future scenarios), coastal
   floods Aqueduct, and cyclones a new IBTrACS 1980–2025 event set scaled to 2075 following Knutson et al. (2020).
   Flood damage and downtime follow FEMA Hazus, with functionality thresholds (SI S3).
6. **Valuation.** The NPV is now defined explicitly and built from Indian tariff and cost benchmarks (Methods; SI
   S1.4).
7. **Structure and length.** The manuscript follows the Nature Climate Change Article format. The introduction
   ends with an explicit research question, technical detail has moved to the SI, the appendices are gone, and
   the main text has six display items.

## Reviewer 1

**1.1 — Financial loss estimates: define the NPV, data sources and methodology.**
We now define the NPV in the Methods (Asset-level financial impact) and give the formulas in SI S1.4 (Eqs. S1–S2)
with the parameters in Table S1. An asset's value is its discounted EBITDA over a 10-year horizon plus a perpetuity
of its undisrupted cash flow, at a 10% nominal discount rate (CERC financing norms). Revenue follows from GEM
capacities and Indian FY2023-24 benchmarks:
- plants: 68% load factor at INR 4.6/kWh, with a two-part tariff, so the capacity charge is lost during an outage
  and the fuel cost is avoided;
- mines: national output over modelled capacity, at the Coal India price;
- terminals: handling charges.

Capital damage is the damage fraction times the replacement value (INR 8.34 crore/MW for plants, National
Electricity Plan; INR 244 crore per Mt/yr for mines, Coal India sanctions). A day of lost output costs the
contribution margin (revenue minus avoided variable cost). The loss of a run is the change in the summed value
of the 445 assets (USD 101 bn), in percent. Insurance is not modelled.

**1.2 — Supply-chain data: what is a link, quantities and prices, truncation.**
SI S1.1–S1.2 now describe the data.
- **Links:** a link is a supplier–client pair, a mine or terminal that delivers coal to a plant. The links were
  compiled from public reports, company disclosures and the fuel supply agreements of the Coal India subsidiaries
  published by the Coal Consumers' Association of India. Linkages reported at firm or coalfield level were assigned
  to that firm's or coalfield's assets within 1,000 km. **[AUTHORS: number of links per source and share assigned
  from firm- or coalfield-level linkages; SI TODO.]**
- **Quantities and prices:** the data contain neither; quantities are derived as described under 1.3.
- **Coverage:** measured against the GEM trackers, the network covers 81% of India's operating coal power capacity
  (197 of 243 GW), 84% of its operating coal mine capacity and 71% of its operating coal terminal capacity.
- **Truncation:** the mines also sell to plants, industries and traders outside the network. The base case treats
  the network as the whole market; a robustness variant keeps the outside buyers ("open market"). The conclusions
  hold in that variant except the larger supply-chain share in the tail (C2) (SI S5.2).

**1.3 — Calibration of A; Leontief production and substitution between suppliers.**
- **The matrix A:** it is 445 × 445, with 903 non-zero entries, one per link, and is now built from tonnes
  (Methods; SI S1.3). A supplier's output is split over its clients in proportion to their coal need (capacity ×
  load factor × specific coal consumption), and plants order from their suppliers in these shares. The supplier
  shares within a plant's input have a median of 0.08, and the largest supplier delivers a median 43% of a plant's
  coal (SI S1.3).
- **Substitution:** we agree that fixed shares overstate rigidity. In the revised base case, the Leontief
  constraint applies to products (domestic coal, imported coal, power), not to suppliers:
  - orders are split by each supplier's available capacity, so a plant shifts its orders to the suppliers that can
    still deliver;
  - all domestic grades substitute for each other;
  - a plant whose stock stays below half its target for 14 days adds up to five unlinked mines or terminals within
    1,000 km (coal swaps, e-auctions);
  - a mine sells half the offtake of a disrupted client elsewhere.
- **Robustness:** each rule is varied, from rigid contracts with separate grades and no new suppliers to a
  flexible market where all coal substitutes, new suppliers are found after 3 days and all lost offtake is sold
  (SI Table S2, S5.3). Across these variants the supply-chain share ranges from 14% (flexible behaviour; open
  market) to 65% (a fifth of the observed coal stocks). It exceeds 10% in all 59 variants.

**1.4 — Behaviour backed by data; one sector, not the economy; tail events.**
- **Data behind the behaviour:**
  - plant coal stocks follow 55 CEA Daily Coal Stock Reports (July 2024 – October 2026), with seasonal targets
    and persistent differences between plants (simulated monthly median within 2.4% of the observed one);
  - demand and mine output follow the Ministry of Coal's monthly profiles;
  - mines build pithead stocks before the monsoon, as in Coal India's offtake data;
  - rail transit uses the Indian Railways average freight speed, with a monsoon lag estimated from the CEA receipts
    at rail-fed versus pithead plants.

  SI Table S2 lists every rule with its source. The model reproduces the September stock minimum and the March
  peak of mine output (SI S4).
- **Scope:** we now state in the introduction that the analysis covers one sector, and that supply chains within
  an industry are usually better coordinated than supply chains across industries.
- **Tail events:**
  - the supply-chain loss is more concentrated in bad runs than the direct loss: its mean over the worst 5% of
    runs is 1.61 times its overall mean, against 1.41 for direct losses (SSP5-8.5, medium protection; Results);
  - the suppliers with the most clients (the Singrauli mines) are not flood-exposed, so the tail arises from many
    concurrent disruptions rather than from a few hubs;
  - replaying cyclones Hudhud and Fani through the model checks the behaviour during real events (SI S4.6).
  **[AUTHORS: optionally add which states and owners drive the worst runs.]**

## Reviewer 2

**2.1 — Reconstructed network: sensitivity to alternative configurations.**
We added four ensembles of 100 alternative networks each (SI S5.5):
- rewiring that preserves every asset's in- and out-degree, the coal grade of each link and its distance band;
- the same with coarse distance bands;
- 25% of the links removed;
- 25% more links.

The supply-chain share is 26–27% on every ensemble, against 28% on the observed network. Network-informed
protection beats exposure-based protection on 97–100% of the alternative networks (Discussion; SI Tables
S13–S14).

**2.2 — Identical protection costs.**
We now report the loss avoided per USD of replacement value protected, a proxy for cost-effectiveness if
protection costs scale with asset value (Results; SI S5.6, Table S16). On that basis, exposure-based protection
avoids the most loss (29%, against 16–17% for random and network-informed protection), because it selects smaller
assets. The ranking per unit of cost can therefore differ from the ranking per asset, and we say so in the Results
and the Discussion. A full cost model is outside the scope of the study.

**2.3 — Empirical basis of the disruption functions.**
- **Floods:** downtime now follows the FEMA Hazus restoration times by depth and occupancy class (Hazus 5.1,
  Tables 6-7 and 6-14), with functionality thresholds: 1.22 m for plants (switchgear) and 0.3 m for mines and
  terminals (access). Access outages are documented for Krishnapatnam (2015) and Dipka (2019) (SI S3.2).
- **Cyclones:** the downtime curve remains fitted to Indian case studies, now presented with its data, fit,
  uncertainty range and limitations (SI S3.5). We checked it against documented downtime at specific assets
  (Simhadri and Visakhapatnam port during Hudhud, Paradip and Dhamra during Fani, Mundra during Biparjoy; SI S4.5).
- **Robustness:** the downtime assumptions are varied (the submitted curve, no thresholds, caps of 90 and 180
  days) and do not change the conclusions (SI S5).

**[AUTHORS: two case studies, Mocha (Myanmar) and Sitrang (Bangladesh), are not Indian events: keep them with a
justification or drop them and refit; SI TODO.]**

**2.4 — Validation of supply-chain propagation; benchmarking against documented disruptions; quantitative metrics.**
- **Calibration and checks (SI S4):** only the plant stock targets are fitted to observations. The other
  comparisons are checks:
  - mine output peaks in March at 1.34 times the annual mean (observed 1.43);
  - 76% of simulated floods start in June–September (EM-DAT: 77%);
  - storms of category 1 and above occur 1.72 times a year (observed 1.80);
  - with medium protection, lost output is 59–67% of the mean loss, against 49–64% in documented floods in
    Thailand (2011) and Kerala (2018).
- **Benchmarks in the introduction:** the October 2021 coal stock crisis, when heavy rains in the coalfields cut
  plant stocks to about four days of requirement, and the August 2017 flood closure of the Katihar rail division.
- **Case studies:** the replay of Hudhud shows that the model overstates the capital damage at NTPC Simhadri about
  9-fold. A variant with cyclone damage scaled to match Simhadri leaves all conclusions unchanged; we report this
  as a limitation.

**2.5 — Sectoral scope: transmission, distribution, transport.**
- **Transport:** rail transport is now included. Links follow OpenStreetMap rail routes with transit times, a
  monsoon lag, and closures after floods and cyclones in the basins they cross. Rail accounts for part of the
  supply-chain loss (Table 2).
- **Transmission and distribution:** they remain outside the model. The Discussion now explains how they would
  change the results: their failures would add a pathway, by which undamaged plants cannot deliver power, and
  would raise the losses; the interconnected grid could also shift generation to unaffected plants. For Fani,
  the reported power-sector damage was all in transmission and distribution (SI S4.6), which illustrates the
  importance of this layer for future work.

**2.6 — RCP versus SSP terminology; rationale for projections and scaling factors.**
- **Labels:** we use SSP1-2.6 and SSP5-8.5 throughout.
- **Inputs per scenario (SI S3.1):**
  - river floods use the GIRI maps for 2051–2100;
  - cyclone frequencies per category are scaled to 2075 following Knutson et al. (2020), converted to our
    1980–2025 baseline following Jewson (2021), with the 10th and 90th percentiles as robustness variants;
  - coastal floods use Aqueduct for 2080: RCP8.5 for SSP5-8.5 and RCP4.5 for SSP1-2.6, as Aqueduct has no RCP2.6.
    The table footnotes state this.

**2.7 — Tables insufficiently discussed; uncertainty ranges.**
- **Tables:** the Results now use medium protection (the current Indian average) as the reference case and discuss
  every row and column of the loss tables, including SSP1-2.6, and the decomposition of the loss into capital damage, downtime and the
  supply-chain components through commercial links and rail.
- **Uncertainty:** all tables report 90% bootstrap intervals of the tail quantiles. The adaptation figure shows
  bootstrap bands, and every conclusion is reported with a paired bootstrap verdict across the robustness
  variants (SI S5.2).

**2.8 — Generalisability.**
We now present the quantitative results as specific to India's coal and power network and the modelling
framework as the transferable part (introduction, Discussion). Claims of "dominance" of supply-chain losses
have been removed.

**2.9 — Proofreading (e.g. Hudhud).**
We corrected the storm names and checked scenario labels, units and references throughout.

**2.10 — Annexures.**
The appendices have been removed. Their content was shortened and moved to the Supplementary Information,
which Nature Climate Change does not limit in length.

**2.11 — Length; technical detail to the SI.**
Hazard generation, calibration, the model equations, the parameter tables and the validation are now in the SI.
The main text is about 2,700 words with six display items, within the journal's limits. The Methods give a compact
summary with pointers to the SI.

**2.12 — Structure: explicit research question; position of the methods.**
The introduction now ends with the research question: how much of the financial risk that floods and tropical
cyclones pose to India's coal and power sector arises from the propagation of disruptions through its supply
chain, how this share changes in the tail and with better flood protection, and whether supply-chain information
helps to target adaptation. Following the Nature Climate Change format, the Methods come after the Discussion.
