
Reviewers' comments:

Reviewer #1 (Remarks to the Author):

This paper quantifies the economic impact of extreme weather events on India’s coal and power industry by using an agent-based model. It simulates the locations and intensities of tropical cyclones and floods, their direct impacts on coal and power industry facilities, and their indirect impacts mediated by supply chain disruptions.

The paper finds, consistent with the broader literature on supply chain disruptions, that half of the total impact arises from indirect effects. It derives policy implications on loss-preventive adaptation strategies for climate change. First, as the protection level of production facilities increases, the industry-wide risk shifts toward tail events in which supply chain disruption plays an important role. Second, network-informed protection allocation significantly improves industry-wide efficacy compared with cases in which the supply chain network is not considered.

The paper provides a meticulous modeling of the impact of cyclones and floods on production sites. The paper's weakness lies in its data and modeling of production behavior, as I detail below.

1. The financial loss estimates used in the paper should be fully explained.

The economic outcome under study is the aggregate net present value (NPV). The NPV should be defined and explained in the context of the firms and establishments studied in the paper. What is the data source and the computation methodology?

2. The supply chain data should be fully explained.

Figure 2 and Section 6.4 are not enough to understand the scope of data the paper uses. What does the supply chain link mean here? Do you observe trade quantity and price? Do you observe all transactions, or is there any truncation?

3. Calibration of the supply chain should be more clearly explained.

Section 6.4 provides a mapping of the data to the model, but it is insufficient. The technical coefficients matrix A is the key. Does it have a size of 445? How does it reflect the data I asked about above?

A key question relevant to the paper is how flexible the input structure is. Suppose that a production site has two suppliers. In the paper, a Leontief production function is assumed, which precludes substitution between the two suppliers when a weather shock hits one of them.

It is not fully realistic to assume that the industrial system lacks such flexible rewiring when a rare shock hits. Analysis of the matrix A can indicate possible overestimation of the effect of supply chain disruptions under the Leontief assumption.

4. Agents’ behavior should be backed by data.

Section 6.3 describes the model agents’ behavior. The connection to production data seems quite limited.

The paper examines 445 production establishments. This is complex enough, but much smaller compared to the supply-chain analyses cited in the paper. In that sense, this paper is an analysis of one broad sector (power) rather than an economy-wide analysis. This difference should be noted, as industry supply chains are usually better coordinated than inter-industry supply chains.

The agent-based modeling (ABM) approach to production is warranted only if the behavioral rule applies across a wide range of production environments, including extreme weather and supply chain disruptions. A mechanical, behavioral rule based on Leontief fixed shares and government-set inventory policy may not be a good model of behavior during rare events. Perhaps, analysis of tail events identified by simulations may help convince the validity of the ABM approach.

Reviewer #2 (Remarks to the Author):

The Criticality of Supply Chains in Modeling Impact and Adaptation Mechanisms for Extreme Weather Events

The paper is novel and methodologically sound, and thematically relevant, but it would benefit from stronger treatment of uncertainty, network data limitations, validation, and adaptation-cost assumptions .

This manuscript presents an ambitious and good contribution to the growing literature on climate risk, infrastructure resilience, and supply-chain dynamics. The integrated modeling framework that combines stochastic simulations of floods and tropical cyclones with an agent-based representation of India’s coal-power supply chain and a discounted cash flow valuation model and seeks to quantify both direct physical damages and indirect losses arising from cascading disruptions across interconnected infrastructure systems. By focusing on asset-level interactions and explicitly modeling supply-chain dependencies, the paper addresses an important gap in current climate-risk assessment approaches, which often remain limited to direct impacts on individual assets or aggregate sectoral analyses.

The paper’s contribution lies in demonstrating that indirect supply-chain disruptions constitute a substantial share of total climate-related financial losses and become increasingly important in the tail of the loss distribution. The finding that supply-chain effects can account for approximately half of total losses and dominate extreme-loss scenarios is both policy relevant and conceptually important. The authors say that adaptation strategies informed by network structure significantly outperform random or exposure-based adaptation approaches, suggesting that system-wide resilience planning should complement traditional asset-level protection measures and therefore contributes to ongoing discussions regarding climate adaptation, infrastructure planning, and financial disclosure of climate risks.

The manuscript is generally well structured. The introduction effectively motivates the research problem and situates the study within the broader literature on climate-risk propagation, supply chains, and critical infrastructure. The discussion of previous studies is balanced and identifies a genuine research gap in integrating probabilistic hazard modeling with asset-level supply-chain dynamics. The focus on India's coal-power sector is justified given the sector's economic importance, exposure to climate hazards, and ongoing transition challenges.

One key point of the paper is the methodological integration of multiple modeling approaches. The combination of stochastic hazard generation, agent-based supply-chain simulation, and financial valuation represents a framework capable of capturing interactions that are often neglected in conventional climate-risk assessments. The inclusion of both floods and tropical cyclones, along with their interactions, is particularly interesting and reflects the growing recognition of compound and cascading climate risks. The use of daily-resolution simulations further enhances realism by allowing temporal clustering of events and the dynamic emergence of operational disruptions.

The agent-based model itself is another point to capture inventory management, production constraints, transportation delays, demand adjustments, and recovery dynamics. The modelling of cascading effects through supplier-customer relationships provides a richer representation of systemic vulnerability than aggregate input-output approaches. The detailed ODD protocol and methodological transparency also improve reproducibility and make the framework potentially transferable to other sectors and regions.

The policy implications are articulated and constitute one of the paper’s most compelling aspects. The evidence that network-informed adaptation substantially improves resilience compared with exposure-only strategies is convincing and has practical implications for governments, investors, and infrastructure planners. The finding that inventories provide only limited protection against prolonged disruptions is also valuable because it challenges common assumptions regarding resilience strategies and highlights the importance of addressing structural network vulnerabilities.

Despite these strengths, several issues should be addressed before publication. First, the manuscript relies heavily on reconstructed supply-chain relationships due to incomplete data availability. Although the authors acknowledge this limitation and describe their calibration procedures, the implications for the robustness of the results require more extensive discussion. Because network topology is central to the paper’s conclusions, uncertainty surrounding supplier-customer relationships could significantly influence estimates of centrality, propagation effects, and adaptation effectiveness. Additional sensitivity analyses examining alternative network configurations would strengthen confidence in the findings.

Second, the adaptation analysis assumes identical protection costs across all assets. While the authors explicitly acknowledge this simplification, the assumption is particularly important because it underpins the conclusion that network-informed adaptation is substantially more efficient. In reality, adaptation costs vary considerably according to asset type, size, location, technology, and hazard exposure. A discussion of how heterogeneous adaptation costs might alter the ranking of adaptation strategies would improve the practical relevance of the results. Ideally, a sensitivity analysis could be included to test the robustness of the conclusions under alternative cost assumptions.

Third, while the model incorporates hazard simulations, the empirical support for the treatment of vulnerability and disruption functions appears less robust. In particular, the disruption functions for tropical cyclones are developed due to the limited available evidence. The paper would benefit from a more detailed explanation of the empirical basis for these functions and a clearer presentation of the associated uncertainties. Since disruption duration is a key determinant of indirect losses, uncertainty in these parameters may substantially influence the magnitude of supply-chain effects.

Fourth, the validation section could be strengthened. The comparison with Cyclone Fani and Cyclone Hudhud provides useful evidence regarding asset-level impacts, but validation of supply-chain propagation remains relatively indirect. While the authors correctly note the scarcity of empirical network-level loss data, additional benchmarking against documented supply-chain disruptions in India or other comparable contexts would enhance credibility. More quantitative validation metrics could also help readers assess model performance.

Another limitation concerns the sectoral scope of the analysis. The study focuses on coal mines, terminals, and coal-fired power plants, but excludes transmission networks, distribution systems, transportation infrastructure, and intersectoral dependencies. The authors acknowledge this limitation, yet some of the conclusions regarding systemic risk may be affected by the omission of these additional layers of infrastructure. Since transmission and transport networks often play critical roles in climate-related disruptions, future work should consider integrating these components. The discussion section could elaborate further on how these omitted sectors might alter the magnitude and pathways of cascading effects.

The manuscript would also benefit from greater clarity regarding climate scenarios. The text alternates between RCP and SSP terminology, sometimes referring to RCP2.6 and RCP8.5 and elsewhere to SSP1-2.6 and SSP5-8.5. Although these scenarios are related, consistency in terminology would improve readability and avoid potential confusion. Similarly, the rationale for selecting specific climate model projections and scaling factors could be discussed in greater detail.

From a presentation perspective, the figures are generally informative, but some could be improved. Several key results depend on tables that are not sufficiently discussed in the text. Further interpretation of the quantitative findings would help readers understand the mechanisms driving the reported differences across scenarios. In addition, uncertainty ranges around adaptation benefits and loss estimates could be visualized more explicitly.

The discussion successfully highlights the importance of systemic approaches to climate adaptation. However, the paper occasionally overstates the generalizability of its findings. While the modelling framework itself is potentially transferable, the quantitative results are highly specific to India's coal-power sector and should be presented in that lens

Also check on common oversignts like Hud hud is some place is noted as Hud Huh

Also, Annexures are good but too many and too much, check with the journal guidelines

Further point concerns the overall length and structure of the manuscript. While the study's methodological sophistication is appreciated, the paper is currently quite lengthy and contains substantial technical detail. Several sections, particularly those describing hazard generation, calibration procedures, mathematical formulations, and validation exercises, could potentially be streamlined and partially relocated to supplementary materials. Many leading journals encourage authors to maintain a clear distinction between the principal scientific narrative and highly technical implementation details. Consolidating some methodological descriptions, equations, parameter discussions, and calibration procedures would improve readability and allow readers to focus more clearly on the study's key scientific contributions and policy implications. The current manuscript occasionally risks obscuring its central findings due to the extensive methodological exposition.

And the structure in general may have a clear introduction, a research question may be, and order the script with methodology followed by results, etc, not sure if the journal allows method section after conclusion
