"""Biology & Physiology individually authored native-mechanics case bank (8 archetypes x 8 cases = 64)."""

from __future__ import annotations

from typing import Any

DOMAIN_MENU: list[str] = [
    "Administer targeted receptor antagonists to dampen self-amplifying biochemical signaling and arrest escalating cellular activation.",
    "Restrict substrate arrival and pace cellular entry so crowded metabolic pathways finish processing active complexes.",
    "Moderate corrective hormone doses and integrate multi-hour physiological trends before adjusting endocrine titration schedules.",
    "Verify clinical interventions against direct organ-function assays and patient survival outcomes alongside routine lab markers.",
    "Partition limiting nutrient delivery across competing tissue compartments using regulated vascular distribution and uptake quotas.",
    "Measure depleted internal storage reserves directly and repair chronic upstream deficits before clinical vitals decompensate.",
    "Break mutually stalled physiological dependencies by supplying exogenous interim support and sequencing organ reactivation steps.",
    "Isolate failing functional units with strict transfer ceilings and curtail nonessential demand across neighboring parenchyma.",
]

CASES: list[dict[str, Any]] = [
    # =========================================================================
    # A1_Autocatalytic_Runaway (mismatch -> A2_Congestion_Thrashing)
    # =========================================================================
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Microvascular Thrombin Amplification",
        "sentences": [
            "During healthy circulation, vascular lining displays thrombomodulin and heparan sulfate so plasma clotting enzymes stay dormant inside capillary beds.",
            "Bacterial endotoxemia strips glycocalyx coats off mesenteric arterioles, exposing subendothelial tissue membrane proteins to circulating clotting factor VII.",
            "Freshly cleaved thrombin activates cofactors V, VIII, and XI plus platelets; local prothrombin cleavage multiplies past antithrombin quenching.",
            "Dense fibrin meshwork seals microvessels across kidneys and lungs, consuming platelets until simultaneous microvascular ischemia and mucosal hemorrhage develop.",
        ],
        "generic_stall": "Across the mesenteric microvasculature, hemostatic steadiness deteriorates rapidly and capillary perfusion becomes unstable until hematologic treatment starts.",
        "remedies": {
            "stabilize": "Infuse unfractionated heparin into mesenteric veins, raise plasma antithrombin levels, and cool capillary beds to neutralize serine proteases and halt cofactor cleavage.",
            "backfire": "Infuse prothrombin complex into mesenteric veins, raise plasma fibrinogen levels, and warm capillary beds to speed fibrin polymerization and stiffen microvessel clots.",
            "mismatch": "Stagger platelet transfusions into mesenteric veins, pace fresh plasma drips, and thin venous inflow to clear congested sinusoidal sites across capillary beds.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Sepsis Macrophage Cytokine Storm",
        "sentences": [
            "Resident visceral macrophages normally clear occasional bacteria with brief interleukin pulses that fade once anti-inflammatory mediators calm vascular linings.",
            "When bowel perforation spills gram-negative endotoxin into peritoneal lymphatics, splenic and hepatic phagocytes initiate intense Toll-like receptor signaling.",
            "Secreted tumor necrosis protein injures capillary linings as spilled intracellular alarmins summon neutrophils and prime fresh phagocyte discharge past interleukin-10 clearance.",
            "Refractory vasodilation and plasma leak intensify across visceral organs, sinking arterial pressure into distributive shock with severe hypoxia.",
        ],
        "generic_stall": "Visceral vascular tone and immune balance unravel sharply following peritoneal contamination, leaving organ oxygenation compromised until clinicians intervene.",
        "remedies": {
            "stabilize": "Administer interleukin-6 receptor blockade during shock and infuse pulsed glucocorticoids to blunt macrophage signaling and quiet capillary alarmin release inside visceral beds.",
            "backfire": "Trim glucocorticoid therapy during shock and infuse leukocyte colony-stimulating factors to restore intense neutrophil recruitment and amplify inflammatory signaling inside visceral beds.",
            "mismatch": "Lower antimicrobial infusion rates during shock and stagger lymphatic drainage sessions to clear congested splenic dendritic junctions and complete antigen priming inside visceral beds.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Cortical Glutamate Excitotoxicity",
        "sentences": [
            "Sustained by astrocytic sodium-coupled transporters, cortical synapses sweep excitatory glutamate away within milliseconds so dendritic potentials remain brisk and focal.",
            "Embolic blockage of a middle cerebral branch deprives penumbral neurons of cellular ATP and collapses resting membrane voltage across synaptic knobs.",
            "Because leaked extracellular glutamate opens NMDA pores, strong calcium surges depolarize nearby axons and provoke secondary vesicular discharge beyond glial reuptake.",
            "Spreading depolarization sweeps outward across the penumbra, yet surviving cortical regions keep converting into expanding necrotic infarction.",
        ],
        "generic_stall": "Electrical stability across the affected cerebral hemisphere degrades steadily, threatening viable penumbral tissue unless neuroprotective care starts.",
        "remedies": {
            "stabilize": "Give intravenous magnesium NMDA blockers, cool core temperature mildly, and keep neuronal membranes sedated to cut dendritic calcium influx across ischemic cortex.",
            "backfire": "Give cholinergic cortical stimulants, warm core temperature gently, and halt membrane sedatives to heighten dendritic electrical arousal across ischemic penumbral cortex.",
            "mismatch": "Trim peripheral sensory inflow, stagger cortical stimulation trains, and quiet afferent traffic so crowded presynaptic endocytic pits recycle vesicles across ischemic cortex.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Exertional Hyperthermia Sweat Failure",
        "sentences": [
            "While endurance athletes work in temperate air, skin vasodilation and eccrine sweat evaporation match muscular thermal output to hold body temperature flat.",
            "After hours of marching in humid desert air, plasma depletion lifts core temperature above forty degrees Celsius and dims evaporative cooling.",
            "Hot tissue speeds cellular enzymatic rates and uncouples mitochondrial respiration, generating extra thermal load even as visceral ischemia halts hypothalamic sweat commands.",
            "Core temperature climbs toward forty-two degrees until endothelial proteins denature and encephalopathy joins circulatory collapse.",
        ],
        "generic_stall": "Thermoregulatory coordination falters under humid heat stress, leaving core temperature and cardiovascular performance erratic until clinical management intervenes.",
        "remedies": {
            "stabilize": "Submerge the trunk in cold water, infuse chilled saline into peripheral veins, and fan wet skin to pull thermal energy out of hot muscle.",
            "backfire": "Wrap the trunk in dry insulating fleece, cap oral fluid volume, and halt cold immersion to protect circulating sodium and vascular tone across muscle.",
            "mismatch": "Schedule regular marching pauses, pace exertion work bouts, and reduce afferent heat signals so congested hypothalamic centers finish dispatching autonomic motor commands.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Acute Pancreatitis Trypsinogen Activation",
        "sentences": [
            "Between meals, pancreatic acinar cells store digestive enzymes as inactive zymogens paired with secretory inhibitors so ducts stay intact.",
            "Once an impacted gallstone blocks the common ampulla, high duct strain fuses zymogen sacs with acidic lysosomes inside acinar cells.",
            "Prematurely formed trypsin cleaves nearby chymotrypsinogen, proelastase, and prophospholipase, digesting cell membranes and exposing fresh lobules to proteolytic activation.",
            "Autodigestion tears into retroperitoneal vessels, though fluid replacement begins, provoking hemorrhagic necrosis and acute lung distress.",
        ],
        "generic_stall": "Exocrine pancreatic integrity deteriorates swiftly after biliary obstruction, producing severe upper-abdominal inflammation and systemic instability requiring urgent care.",
        "remedies": {
            "stabilize": "Enforce complete bowel rest, infuse intravenous serine protease inhibitors, and extract the impacted gallstone endoscopically to quiet intraductal zymogen cleavage across pancreatic acini.",
            "backfire": "Begin rich high-lipid enteral feeds, infuse cholecystokinin analogs, and stimulate brisk pancreatic juice output to flush digestive zymogens past the impacted biliary stone.",
            "mismatch": "Pace gentle duodenal feeding infusions slowly, stagger enzyme boluses, and moderate luminal substrate inflow so congested Golgi lanes complete zymogen granule packaging.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Ventricular Coronary Hypoperfusion Cycle",
        "sentences": [
            "Forceful left-ventricular ejection sustains diastolic aortic pressure that drives oxygenated blood through coronary branches into active heart muscle.",
            "Acute thrombosis of the proximal anterior descending artery impairs wall shortening and drops systolic stroke volume sharply.",
            "Lower arterial driving head starves stenotic coronary branches before collateral vessels dilate, deepening subendocardial hypoxia and weakening contractile force on every beat.",
            "Cardiac index falls toward shock levels even as lung venous congestion mounts and forward circulation fades.",
        ],
        "generic_stall": "Left-ventricular pumping performance and coronary flow decline progressively following arterial thrombosis, leaving organ perfusion severely threatened.",
        "remedies": {
            "stabilize": "Deploy mechanical ventricular offloading support and open the stenotic coronary branch to lower myocardial oxygen burn and elevate diastolic perfusion pressure.",
            "backfire": "Trim arterial vasodilator therapy and escalate beta-adrenergic inotrope infusions to drive vigorous systolic squeezing across stunned anterior ventricular walls under low perfusion.",
            "mismatch": "Lower atrial pacing cadence and stagger intravenous fluid boluses gently to keep congested diastolic filling phases from interrupting sarcomere relaxation under low perfusion.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Complement Membrane Attack Amplification",
        "sentences": [
            "Plasma factor H and endothelial cofactors cleave stray C3b fragments every minute, protecting delicate kidney capillaries from complement pores.",
            "Inherited factor H deficiency meets viral gastroenteritis, depositing initial C3b complexes onto glomerular capillary linings.",
            "Each surface C3b anchors factor B and properdin, by assembling convertases that split plasma C3 into dozens of fresh copies on endothelium.",
            "Membrane attack pores perforate glomerular endothelium, leaving patients with hemolytic anemia, low platelets, and acute oliguric kidney injury.",
        ],
        "generic_stall": "Glomerular microvascular health deteriorates steeply after viral infection, producing falling urine output and hematologic derangement requiring clinical care.",
        "remedies": {
            "stabilize": "Infuse monoclonal anti-C5 blockade, exchange plasma volume, and raise functional factor H regulators to halt convertase cleavage on inflamed glomerular capillary walls.",
            "backfire": "Infuse whole fresh plasma concentrates, cancel anti-C5 blockade, and boost circulating complement protein supply on inflamed glomerular capillary walls.",
            "mismatch": "Stagger intravenous immunoglobulin drips, pace renal pheresis sessions, and slow immune complex inflow so congested phagocytic receptors clear glomerular capillary debris.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Mast Cell Anaphylactic Degranulation",
        "sentences": [
            "Mucosal mast cells keep histamine and neutral proteases locked tighter than other leukocytes, releasing tiny amounts during minor encounters.",
            "Parenteral penicillin cross-links surface IgE antibodies across bronchial and vascular mast cells seconds after injection.",
            "Released tryptase and platelet-activating lipids cleave protease receptors where nearby mast cells and basophils cluster, sparking broad secondary granule discharge.",
            "Severe bronchospasm, laryngeal swelling, and distributive collapse strike together with pulseless arrest minutes away.",
        ],
        "generic_stall": "Airway resistance and systemic vascular tone destabilize abruptly after parenteral drug exposure, demanding rapid bedside intervention.",
        "remedies": {
            "stabilize": "Inject intramuscular epinephrine, administer histamine receptor blockers, and elevate intracellular cyclic AMP inside mucosal mast cells to calm acute mediator discharge.",
            "backfire": "Withhold adrenergic injections, administer hyperosmolar contrast boluses, and push strong capillary flushing to sweep bound drug antigens out of inflamed mucosal beds.",
            "mismatch": "Slow intravenous antibiotic drip speeds, pace competing parenteral infusions, and lower mucosal antigen arrival so congested dendritic junctions finish peptide processing.",
        },
    },

    # =========================================================================
    # A2_Congestion_Thrashing (mismatch -> A3_Delayed_Oscillation)
    # =========================================================================
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Endoplasmic Reticulum Chaperone Folding",
        "sentences": [
            "During balanced secretory demand, endoplasmic reticulum chaperones fold nascent immunoglobulins readily and deliver mature dimers onward to Golgi stacks.",
            "Viral envelope synthesis floods luminal corridors with hydrophobic polypeptides exceeding available BiP and calnexin binding pockets.",
            "Resident chaperones grasp, release, and re-bind half-folded strands; ATPase cofactors waste cellular ATP in futile folding retries that stall protein export.",
            "Mature secretory yield dwindles to a trickle as swollen luminal aggregates trigger cellular stress pathways.",
        ],
        "generic_stall": "Secretory output from the endoplasmic reticulum falters sharply under heavy protein load, threatening cellular viability unless translational balance recovers.",
        "remedies": {
            "stabilize": "Trigger PERK translational pausing, cut nascent polypeptide entry, and open resident BiP chaperone pockets to let stalled chains fold and ship cleanly.",
            "backfire": "Stimulate transcriptional promoter activity, lift translational pausing, and feed heavier nascent polypeptide streams into the endoplasmic reticulum lumen to speed folding.",
            "mismatch": "Scale unfolded-protein kinase adjustments over six-hour luminal baselines and check early glycosylation markers to avoid erratic swings in secretory hormone output.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Ribosomal Stalling On Polyribosome Transcripts",
        "sentences": [
            "Adequate aminoacyl-tRNA pools let polyribosomes glide evenly down messenger RNA strands, releasing completed structural enzymes on schedule.",
            "When acute arginine starvation strikes, leading ribosomes stall over rare codons as initiation factors keep loading fresh subunits upstream.",
            "Trailing complexes bump into stalled leaders as rescue factors split, drop, and re-attach subunits endlessly, keeping elongation from finishing.",
            "Full-length enzyme output drops steeply across the cytosol while free ribosomal subunits stay tied up in collision turnover.",
        ],
        "generic_stall": "Cytosolic protein synthesis slows dramatically during amino acid stress, leaving essential enzymatic output depressed until translational mechanics recover.",
        "remedies": {
            "stabilize": "Lower translation initiation with eIF2 phosphorylation, raise limiting arginine levels, and separate active ribosomes to finish polypeptide elongation without collisions.",
            "backfire": "Amplify cap-binding initiation factors, compress subunit recycling pauses, and load packed ribosome trains onto paused messenger transcripts during arginine deficit.",
            "mismatch": "Tune intravenous arginine drips in quarter-step increments across six-hour peptide slopes to hold translation initiation steady across metabolic shifts.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Renal Proximal Tubule Organic Anion Transport",
        "sentences": [
            "Driven by coordinated basolateral OAT1 carriers and apical efflux pumps, proximal tubular epithelia move organic acids from blood into urine.",
            "Co-administered high-dose methotrexate, probenecid, and salicylate saturate basolateral exchanger pockets across the renal cortex.",
            "Because rival anions knock partially bound drug loose and trigger reverse counter-flux toward plasma, tubular cells expend ATP on nonproductive carrier cycling.",
            "Net urinary methotrexate clearance plunges sharply, yet tubular oxygen use stays maximal and systemic marrow toxicity climbs.",
        ],
        "generic_stall": "Proximal tubular solute clearance degrades abruptly under polypharmacy exposure, allowing serum drug concentrations to climb toward toxic thresholds.",
        "remedies": {
            "stabilize": "Suspend competing organic-acid drugs from infusion lines, stagger methotrexate cycles, and clear basolateral OAT1 exchangers for unidirectional urinary toxin export.",
            "backfire": "Add competing organic-acid diuretics into infusion lines, compress methotrexate cycles, and drive vigorous counter-exchange turnover across renal tubular exchanger membranes.",
            "mismatch": "Tune alkaline urine infusions in small steady increments across six-hour clearance slopes using early glomerular filtration indicators to steady urinary export.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Hepatic Kupffer Phagocytic Clearance",
        "sentences": [
            "While portal blood carries light debris, sinusoidal Kupffer macrophages engulf opsonized microbes briskly and finish phagolysosomal digestion in minutes.",
            "After massive trauma and mismatched transfusion, dense erythrocyte stroma and circulating immune complexes flood hepatic sinusoids together.",
            "Overwhelmed phagocytes latch onto, half-ingest, and drop competing opsonized clusters, locking Fc and complement receptors across sinusoidal linings.",
            "Bloodstream clearance falls nearly flat until circulating microaggregates slip past the liver into fragile pulmonary capillaries.",
        ],
        "generic_stall": "Hepatic reticuloendothelial clearance weakens markedly after heavy particulate influx, leaving circulating debris elevated and distant vascular beds exposed.",
        "remedies": {
            "stabilize": "Filter donor blood units beforehand, stage plasma exchange intervals, and allow sinusoidal Kupffer cells time to complete full particle digestion inside hepatic beds.",
            "backfire": "Accelerate colloid bolus infusions, add concentrated opsonin mixtures, and load heavy particulate clusters onto sinusoidal macrophage receptors inside hepatic beds.",
            "mismatch": "Modify anti-inflammatory infusions gradually over multi-day complement slopes and check serial hepatic blood-flow markers to keep steroid dosing steady inside hepatic beds.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Synaptic Vesicle Endocytic Recycling",
        "sentences": [
            "Between moderate action potentials, motor nerve terminals retrieve fused vesicle lipid using clathrin pits and refill acetylcholine quanta readily.",
            "Once prolonged high-frequency tetanus hits, flattened vesicle membrane piles across the active zone quicker than dynamin scission pinches off buds.",
            "Adaptor proteins crowd overlapping patches, building and aborting malformed clathrin coats in endless loops while functional vesicle pools evaporate.",
            "Neuromuscular transmission fades sharply, though motor axons keep firing rapidly, producing steep contractile fatigue.",
        ],
        "generic_stall": "Neuromuscular transmission fades under sustained firing, reducing endplate depolarization reliability unless presynaptic vesicle turnover recovers.",
        "remedies": {
            "stabilize": "Insert brief stimulus rest gaps, lower motor firing cadence, and allow presynaptic dynamin rings time to pinch off and refill mature synaptic vesicles.",
            "backfire": "Cut stimulus rest gaps, elevate motor firing cadence, and add potassium-channel blockers to push heavier exocytic volleys into the active presynaptic zone.",
            "mismatch": "Modify cholinesterase inhibitor doses in gentle quarter-step increments across multi-hour clinical strength slopes to hold neuromuscular endplate responses steady across outpatient clinic visits.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Pulmonary Alveolar Macrophage Mucociliary Clearance",
        "sentences": [
            "Ciliated bronchial cells and resident macrophages lift inhaled dust steadily up the mucociliary escalator for brisk pharyngeal removal.",
            "Heavy foundry silica inhalation loads terminal bronchioles with dense abrasive dust rafts trapped in thick viscous mucus.",
            "Cilia beat out of sync before mucus plugs budge, and phagocytes engulf, burst, and re-ingest freed silica grains without lifting particles upward.",
            "Net dust removal stalls even as ciliary fuel demand stays maximal and fibrogenic grit lodges in distal airways.",
        ],
        "generic_stall": "Lower airway clearance deteriorates during dense particulate exposure, leaving mucociliary transport impaired and distal lung tissue inflamed.",
        "remedies": {
            "stabilize": "Remove foundry silica inflow, deliver nebulized mucolytics, and thin sticky airway plugs so coordinated ciliary sweeps lift particles upward across terminal bronchioles.",
            "backfire": "Hold continuous foundry shifts active, increase cough suppressants, and drive heavier alveolar macrophage influx into obstructed terminal bronchioles across work weeks.",
            "mismatch": "Revise bronchodilator inhalers in mild weekly increments anchored to multi-week spirometry trends and early morning airflow readings across terminal bronchioles.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Lymph Node Paracortical T-Cell Scanning",
        "sentences": [
            "Every naive T lymphocyte normally traverses lymph node paracortical conduits freely, forming lasting conjugates with antigen-bearing dendritic cells.",
            "Polyclonal superantigen exposure floods high endothelial venules with migrating leukocytes and fills fibroblastic reticular tracks tightly.",
            "Jostling lymphocytes brush past dendritic arms, by forming brief abortive contacts and detaching short of complete costimulatory maturation.",
            "Pathogen-specific clonal expansion drops steeply, leaving swollen inflamed nodes humming with frantic yet unproductive cell traffic.",
        ],
        "generic_stall": "Adaptive priming inside draining lymph nodes falters amid acute inflammation, impairing pathogen-specific T-cell output until nodal traffic normalizes.",
        "remedies": {
            "stabilize": "Modulate sphingosine-1-phosphate lymphocyte entry, curb superantigen influx, and allow paracortical dendritic hubs to complete stable clonal T-cell priming inside inflamed nodes.",
            "backfire": "Administer chemokine recruitment agonists, widen venular entry gates, and draw larger naive lymphocyte surges across packed paracortical conduits inside inflamed nodes.",
            "mismatch": "Modify immune cytokine doses in gentle multi-day steps anchored to multi-day lymphocyte slopes and early fever readings inside inflamed lymph nodes.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Autophagosome-Lysosome Fusion Clearance",
        "sentences": [
            "Healthy neurons shuttle nascent autophagosomes quicker than debris accumulates, gliding over dynein tracks to merge freely with acidic lysosomes.",
            "Acute proteasome blockade unleashes abundant ubiquitinated protein clumps that trigger massive simultaneous autophagosome formation.",
            "Dense vesicles obstruct retrograde microtubule lanes where limited Rab7 and SNARE adapters sit, cycling through aborted docking retries and failed fusions.",
            "Undigested cytoplasmic aggregates climb rapidly with acidic lysosomes trapped behind stalled cargo on degenerating axons.",
        ],
        "generic_stall": "Intracellular organelle recycling breaks down under proteotoxic stress, leaving neuronal cytoplasm burdened with accumulating debris unless clearance resumes.",
        "remedies": {
            "stabilize": "Trim upstream autophagosome induction, expand lysosomal biogenesis, and clear congested axonal microtubules so queued vesicles complete lytic fusion inside stressed neurons.",
            "backfire": "Stack potent mTOR inhibitors, accelerate upstream autophagosome biogenesis, and pack thicker vesicle batches over active microtubules inside stressed neurons.",
            "mismatch": "Scale proteostasis agents in weekly quarter-steps guided by multi-week aggregate clearance averages and early axonal transport biomarkers inside stressed neurons.",
        },
    },

    # =========================================================================
    # A3_Delayed_Oscillation (mismatch -> A4_Proxy_Metric_Gaming)
    # =========================================================================
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Cheyne-Stokes Respiratory Chemoreceptor Drive",
        "sentences": [
            "During brisk cardiac circulation, brainstem chemoreceptors sample arterial carbon dioxide in seconds and steer calm diaphragmatic breathing.",
            "Advanced systolic heart failure stretches blood transit from pulmonary capillaries to carotid and medullary sensors to thirty seconds.",
            "Forceful breaths blow off alveolar carbon dioxide past baseline; when delayed hypocapnic blood reaches medullary sensors, respiratory drive goes silent.",
            "Deep roaring hyperpnea alternates with eerie prolonged apnea all night, fragmenting sleep and starving myocardium of oxygen.",
        ],
        "generic_stall": "Nocturnal respiratory rhythm grows persistently erratic in advanced heart failure, compromising arterial oxygenation and restorative sleep.",
        "remedies": {
            "stabilize": "Initiate low-gain adaptive servo-ventilation during sleep, shorten lung-to-brain transit, and average tidal adjustments across multi-minute respiratory windows to steady breathing.",
            "backfire": "Elevate ventilator trigger gain during sleep, tighten carbon-dioxide boundaries, and deliver large rescue tidal blasts during brief sensor blips to speed correction.",
            "mismatch": "Review nocturnal arrhythmia logs, daytime walking stamina, and sleep quality with routine apnea-index tallies to verify respiratory outcomes across sleep clinics.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Intensive Insulin Glycemic Titration",
        "sentences": [
            "Pancreatic beta cells secrete rapid biphasic insulin straight into portal blood, holding post-meal plasma glucose inside a smooth ribbon.",
            "When hospitalized diabetics receive subcutaneous insulin analogs, drug absorption takes forty minutes while interstitial glucose sensors trail plasma by fifteen.",
            "Large corrective boluses given during high post-meal readouts stack active subcutaneous hormone as blood sugar already dips, sparking neuroglycopenia and glucagon rebounds.",
            "Ward glucose charts flip between sweaty lows and ketotic highs across successive inpatient shifts.",
        ],
        "generic_stall": "Glycemic control becomes highly unstable during inpatient insulin therapy, producing hazardous metabolic fluctuations demanding revised endocrine care.",
        "remedies": {
            "stabilize": "Widen ward glucose target brackets, estimate active insulin on board, and deliver quarter-step bolus tweaks during multi-hour glucose reviews to smooth readings.",
            "backfire": "Tighten ward glucose target brackets, trim fingerstick spacing, and administer steep correction boluses using single elevated bedside checks to hasten normalization.",
            "mismatch": "Judge inpatient diabetes care on severe hypoglycemia visits, surgical wound closure, and survival with average ward glycated hemoglobin sheets to confirm safety.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Parathyroid Calcium Bone-Renal Regulation",
        "sentences": [
            "Guided by prompt renal calcitriol synthesis, parathyroid chief cells tune hormone output delicately to hold ionized serum calcium flat.",
            "Chronic kidney disease slows vitamin D hydroxylation and bone turnover so intestinal and skeletal calcium responses unfold over seventy-two hours.",
            "Because clinicians jump calcimimetic and calcitriol doses swiftly after isolated lab draws, prior shifts keep lifting serum calcium and trigger severe opposing cuts.",
            "Dialysis patients endure tingling hypocalcemic cramps giving way to hypercalcemic vascular stiffness, yet monthly lab panels never settle.",
        ],
        "generic_stall": "Mineral metabolism drifts persistently out of steadiness in chronic kidney disease, threatening neuromuscular stability and vascular integrity.",
        "remedies": {
            "stabilize": "Extend dose-review intervals to monthly horizons, enact quarter-step calcitriol changes, and check concurrent phosphate and alkaline phosphatase markers to steady calcium.",
            "backfire": "Compress dose-review intervals to weekly checks, enact fifty-percent calcimimetic swings, and reverse vitamin D pills with single-draw calcium departures to speed correction.",
            "mismatch": "Check renal bone care on confirmed fracture counts, coronary calcium scans, and bone biopsies with monthly serum calcium sheets to safeguard patients.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Warfarin Hepatic Clotting-Factor Dosing",
        "sentences": [
            "While daily oral coumarin stays level, hepatic vitamin K inhibition balances circulating prothrombin decay inside safe therapeutic anticoagulation brackets.",
            "After a warfarin tablet change, existing plasma prothrombin takes seventy hours to clear, hiding active hepatic effects from early blood draws.",
            "Clinicians boosting daily tablets steeply on early low INR checks pile liver microsome drug, sending anticoagulation skyward and forcing multi-day holds.",
            "Outpatient clotting logs swing between bleeding hazard and unprotected clotting troughs until dosing rules change.",
        ],
        "generic_stall": "Anticoagulation stability deteriorates across outpatient clinic visits, exposing the patient to heightened thromboembolic and hemorrhagic hazards.",
        "remedies": {
            "stabilize": "Keep daily warfarin unchanged on brief lab blips, adjust weekly totals by ten percent, and review four-day INR slopes with vitamin K intake.",
            "backfire": "Change daily warfarin tablets by fifty percent with single clinic draws, chase next-day target ceilings, and then halt tablets on mild lab rises.",
            "mismatch": "Assess anticoagulation clinics on confirmed bleeding admissions, ischemic stroke counts, and patient survival with single-visit laboratory range charts to confirm safety.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Erythropoietin Marrow Red-Cell Production",
        "sentences": [
            "Between routine red-cell turnovers, renal peritubular cells release quiet erythropoietin streams matching marrow output to senescent erythrocyte removal.",
            "Once exogenous erythropoietin is injected, marrow erythroid progenitors still require a week of maturation before entering circulation as reticulocytes.",
            "Hefty dose hikes ordered during sluggish hemoglobin weeks unleash a delayed red-cell wave spiking blood viscosity and triggering sharp drug halts.",
            "Thick polycythemic blood gives way to fatiguing anemia, though weekly clinic vials stay well stocked.",
        ],
        "generic_stall": "Red-cell counts become persistently erratic during anemia management, straining cardiovascular work and patient stamina until dosing stabilizes.",
        "remedies": {
            "stabilize": "Pace erythropoietin revisions across four-week hemoglobin windows, inspect early reticulocyte counts, and make minor maintenance tweaks to hold blood viscosity level.",
            "backfire": "Tighten hemoglobin bounds, shift erythropoietin reviews to weekly checks, and order steep escalations then abrupt stops during single-week dips to restore targets.",
            "mismatch": "Grade dialysis anemia clinics on patient fatigue scores, vascular access clotting, and exercise stamina with monthly hemoglobin lab sheets to evaluate care.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Hypothalamic-Pituitary-Thyroid Hormone Axis",
        "sentences": [
            "Intact thyroid follicles and pituitary thyrotrophs sustain even metabolic pace through gradual hormone synthesis and slow serum protein binding.",
            "Because free thyroxine carries a seven-day half-life, pituitary thyrotropin takes six weeks to equilibrate following any oral tablet adjustment.",
            "Prescribers changing levothyroxine every ten mornings before pituitary stores settle pile excess hormone up and soon reverse steeply into deficiency.",
            "Tremulous tachycardia gives way to sluggish cold intolerance even as clinic charts undergo constant tablet revisions.",
        ],
        "generic_stall": "Thyroid hormone management remains chronically unsettled across follow-up visits, leaving heart rate and energy stability compromised.",
        "remedies": {
            "stabilize": "Accept gradual six-week thyroid equilibration spans, keep levothyroxine tablets unchanged during waits, and enact twelve-microgram shifts from free thyroxine readings.",
            "backfire": "Order thyrotropin draws every two weeks, tighten midpoint limits, and enact fifty-microgram tablet swings with lagging panel departures to accelerate alignment.",
            "mismatch": "Check thyroid clinical quality on resting heart rhythm, bone mineral density, and daily energy diaries with thyrotropin lab printouts to safeguard patients.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Baroreceptor Vasopressor Infusion Control",
        "sentences": [
            "Every septic patient relies on smooth continuous catecholamine delivery to hold even arterial tone and protect renal perfusion.",
            "Tubing dead space, peripheral venous travel, and automated cuff cycling insert two minutes behind norepinephrine rate adjustments.",
            "Steep pump jumps made during transient cuff dips provoke intense delayed vasoconstriction, by forcing sharp downward cuts that crash pressure anew.",
            "Hypertensive strain yields to hypotensive valleys, leaving kidneys starved and left ventricles battered.",
        ],
        "generic_stall": "Mean arterial pressure fluctuates sharply across intensive-care shifts, stressing cerebral autoregulation and myocardial oxygen supply.",
        "remedies": {
            "stabilize": "Switch to central-line carrier lines to cut tubing lag, widen pressure bands, and make gentle norepinephrine increments across five-minute arterial averages.",
            "backfire": "Enforce tight three-millimeter arterial pressure ceilings, drop carrier flushing, and treat low cuff blips with large norepinephrine pump jumps to protect targets.",
            "mismatch": "Evaluate shock resuscitation on hourly urine output, skin capillary refill, and mental alertness with automated arterial monitor summaries to safeguard organs.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Circadian Melatonin Sleep-Phase Shifting",
        "sentences": [
            "Consistent morning sun and dim nights anchor suprachiasmatic timing tighter than erratic schedules, aligning sleep onset readily.",
            "Core temperature nadir and pineal hormone rhythm take four consecutive nights to adjust following evening melatonin or bright-light therapy.",
            "Shift workers blasting bright midnight lamps and hefty melatonin pills where last night's insomnia struck push biological dusk past target and jolt it opposite.",
            "Early-evening exhaustion yields to pre-dawn wakefulness with severe daytime cognitive fatigue.",
        ],
        "generic_stall": "Circadian sleep alignment remains disrupted across consecutive workweeks, degrading daytime alertness and nocturnal recovery.",
        "remedies": {
            "stabilize": "Hold half-milligram melatonin timing constant over five-night blocks, maintain morning daylight anchors, and calibrate schedules from weekly sleep-diary logs across shifts.",
            "backfire": "Escalate nightly melatonin strength to ten milligrams, shift bright-light lamp hours sharply, and overhaul schedules after restless nights to hasten alignment.",
            "mismatch": "Check shift-worker chronotherapy on daytime reaction-time exams, fasting glucose panels, and safety records with wearable sleep-onset timestamps to confirm real alertness.",
        },
    },

    # =========================================================================
    # A4_Proxy_Metric_Gaming (mismatch -> A5_Commons_Depletion)
    # =========================================================================
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Hemoglobin A1c Aggressive Sulfonylurea Protocol",
        "sentences": [
            "Thoughtful outpatient diabetes care pairs moderate glycemic control with dietary coaching and cardiovascular protection to preserve vitality in older adults.",
            "Regional insurers tie clinic bonuses to the fraction of senior diabetic charts posting glycated hemoglobin beneath six-and-a-half.",
            "Clinicians meet the lab cutoff by stacking maximal sulfonylureas across frail retirees; three-month averages sink as unrecorded nocturnal neuroglycopenia climbs.",
            "Quality portals celebrate benchmark triumph, while emergency visits for falls, arrhythmias, and cognitive decline rise across the cohort.",
        ],
        "generic_stall": "Clinical diabetes outcomes diverge troublingly from routine outpatient charts, leaving elderly patients exposed to escalating medical complications.",
        "remedies": {
            "stabilize": "Accept modest glycated hemoglobin targets in frail elders, weigh severe hypoglycemia visits, and review cardiovascular admissions with routine clinic charts.",
            "backfire": "Cap clinic bonus ceilings at six-point-zero glycated hemoglobin, tie pay to strict compliance flags, and automate sulfonylurea escalation across senior charts.",
            "mismatch": "Coordinate hepatic and peripheral glucose uptake across vascular compartments using regulated insulin-sensitizing schedules so tissues divide fasting fuel evenly.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Sepsis Lactate Clearance Fluid Bolus Protocol",
        "sentences": [
            "Individualized sepsis resuscitation restores tissue oxygen flow by matching fluids, antimicrobials, and pressors to real cardiac function.",
            "When hospital accreditation panels rank emergency units on cutting venous lactate below two millimoles inside three hours, bedside practice narrows.",
            "Teams chase rapid lab drops with huge crystalloid boluses into fragile chests as hemodilution flattens numeric lactate and floods lung capillaries.",
            "Three-hour clearance sheets appear pristine, yet ventilator stays lengthen, kidneys congest, and ward mortality climbs.",
        ],
        "generic_stall": "Post-resuscitation organ recovery worsens across emergency sepsis admissions despite brisk biochemical shifts, signaling need for bedside protocol revision.",
        "remedies": {
            "stabilize": "Grade sepsis units on twenty-eight-day survival, ventilator-free days, and bedside echocardiographic congestion scans with serial venous lactate logs to confirm recovery.",
            "backfire": "Mandate fixed high-volume crystalloid boluses, lower three-hour lactate ceilings, and tie emergency department ratings to quick venous assay drops on arrival.",
            "mismatch": "Assign enforceable per-bed intravenous crystalloid rations across competing regional emergency wards during supply shortages to preserve shared hospital fluid stocks.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Competitive Endurance Hematocrit Blood Doping",
        "sentences": [
            "Built through natural altitude adaptation, expanded red-cell mass pairs with matching plasma volume to sustain aerobic output and fluid circulation.",
            "Endurance federations verify a quick race-morning blood screen disqualifying cyclists whenever venous hematocrit exceeds fifty.",
            "Because riders blend illicit erythropoietin courses with rapid morning saline infusions right before draws, screening fractions pass while total red-cell mass surges.",
            "Pre-race hematology printouts read spotless, yet dehydrated cyclists face thick blood viscosity and nocturnal thromboembolism.",
        ],
        "generic_stall": "Cardiovascular safety across endurance athletes deteriorates subtly despite reassuring pre-race laboratory printouts, demanding stronger oversight.",
        "remedies": {
            "stabilize": "Check longitudinal hemoglobin-mass testing, reticulocyte profiles, and random off-season biological passports with race-morning venous hematocrit checks to safeguard athlete health.",
            "backfire": "Limit testing to race-morning venous hematocrit checks, lower the single disqualification limit to forty-eight, and confine screening to check-in tents.",
            "mismatch": "Allocate individual weekly altitude-chamber hours per squad athlete so shared hypoxic training quarters remain equitably distributed across national racing teams.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "ICU Ventilator Blood-Gas Oxygenation Target",
        "sentences": [
            "While lung-protective ventilation accepts gentle arterial oxygenation, low airway plateau pressures protect delicate alveolar walls from mechanical tearing.",
            "After hospital quality committees start ranking respiratory staff on keeping pulse oximeters over ninety-eight across shifts, bedside settings climb.",
            "Clinicians push monitors to full saturation using hefty tidal volumes and pure oxygen, so reactive radicals and wall stretch scar lung parenchyma.",
            "Oximeter screens glow green until lung fibrosis and delayed extubation rates overtake the intensive unit.",
        ],
        "generic_stall": "Pulmonary mechanics stiffen progressively across mechanically ventilated patients despite reassuring saturation numbers, calling for revised ventilator strategy.",
        "remedies": {
            "stabilize": "Evaluate respiratory units on driving-pressure compliance, ventilator-free outcomes, and post-extubation lung mechanics with routine pulse oximetry logs to preserve airways.",
            "backfire": "Set ninety-nine-percent pulse-oximeter alarm floors, compress upward oxygen adjustment waits, and grade respiratory therapists from bedside saturation displays on rounds.",
            "mismatch": "Meter central hospital oxygen manifold flow individually across wards with unit quotas during winter surges to preserve shared hospital supply pressure.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Oncology Tumor Shrinkage RECIST Trial Endpoint",
        "sentences": [
            "Between early scan checks, durable cancer therapy must eliminate resistant subclones and prolong functional lifespan with tolerable organ toxicity.",
            "Once drug regulators expedite approval rewards for thirty-point radiographic tumor diameter shrinkage at twelve weeks, pipeline priorities pivot.",
            "Harsh cytotoxic cocktails rapidly melt sensitive outer tumor rims and spare hardy drug-resistant stem clones alongside injured myocardium.",
            "Interim scan reports display sharp diameter reduction, though systemic relapse shortens overall lifespan months afterward.",
        ],
        "generic_stall": "Long-term oncologic durability falls short of early radiographic promise, leaving treated cohorts vulnerable to relapse unless trial criteria evolve.",
        "remedies": {
            "stabilize": "Require verified overall lifespan, patient quality-of-life tracking, and durable remission counts with twelve-week radiographic tumor diameter scans in drug trials.",
            "backfire": "Compress accelerated-approval timelines, tighten eight-week radiographic tumor shrinkage targets, and drop multi-year patient lifespan follow-up in oncology drug trials.",
            "mismatch": "Modulate vascular perfusion across tumor beds using localized anti-angiogenic dosing allocations so surrounding healthy parenchyma keeps adequate arterial glucose.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Dairy Cattle Peak Milk-Yield Genetic Selection",
        "sentences": [
            "Balanced ruminant selection preserves sturdy hooves, fertile estrous cycles, and steady nutrient distribution across five productive lactations.",
            "Commercial sire catalogs prioritize breeding bulls on daughters' maximal daily milk liters during first lactation.",
            "Selected cows funnel extreme skeletal calcium and fat stores straight into udder synthesis before immune defenses or uterine healing finish.",
            "Bulk-tank liter charts print record heights even as postpartum ketosis, lameness, and early culling halve productive herd lifespan.",
        ],
        "generic_stall": "Herd metabolic vigor and reproductive longevity erode steadily across high-output dairy farms, calling for comprehensive veterinary reassessment.",
        "remedies": {
            "stabilize": "Weight multi-lactation longevity, conception rates, and postpartum ketone health beside daily milk liters inside genomic dairy sire selection catalogs.",
            "backfire": "Raise selection weight on first-lactation daily milk tonnage, protect bulk-tank leaders, and cull young heifers missing early volume marks.",
            "mismatch": "Assign metered individual feed-bunk mineral rations per cow so dominant heifers leave balanced dietary calcium across communal dairy barn troughs.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Hypertension Office Systolic Target Escalation",
        "sentences": [
            "Every sensible blood-pressure plan balances stroke prevention against standing cerebral perfusion and kidney flow in frail elders.",
            "Pay-for-performance insurer contracts tie clinic pay to holding seated office systolic pressure beneath one hundred twenty.",
            "Prescribers stack triple and quadruple drug combinations onto stiff octogenarian arteries, by producing tidy seated readings and standing blackouts at home.",
            "Clinic portals publish stellar pressure control, leaving hip fractures from syncope and acute kidney injury climbing.",
        ],
        "generic_stall": "Older outpatient cohorts suffer mounting postural dizziness and renal dysfunction despite spotless clinic charts, indicating need for prescribing reform.",
        "remedies": {
            "stabilize": "Evaluate clinic hypertension care on standing orthostatic blood pressure, injurious fall counts, and serum creatinine slopes with seated office cuff checks.",
            "backfire": "Grade clinics by seated systolic cuffs alone, cap bonus targets at one hundred fifteen, and flag senior charts missing extra drugs.",
            "mismatch": "Coordinate renal afferent and efferent arteriolar tone across cortical zones using balanced dosing schedules so cardiac output divides evenly across nephrons.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Hospital Readmission Length-Of-Stay Discharge Metric",
        "sentences": [
            "Safe inpatient recovery matches hospital exit timing better than rigid calendars, verifying clinical steadiness and outpatient medication access.",
            "Hospital finance committees evaluate ward budgets on trimming average inpatient stay lengths beneath four days.",
            "Medical wards move half-recovered pneumonia and heart-failure cases where observation lounges or hasty home exits trim official bed-days.",
            "Administrative stay counts fall neatly with emergency returns, unresolved sepsis, and post-discharge decline mounting across town.",
        ],
        "generic_stall": "Post-discharge patient recovery weakens noticeably across medical wards despite shorter stay tallies, warranting review of clinical discharge criteria.",
        "remedies": {
            "stabilize": "Review thirty-day outcomes, home mobility recovery, and combined emergency-observation visits with inpatient bed-day tallies when evaluating hospital medical wards.",
            "backfire": "Enforce strict seventy-two-hour hospital stay caps, flag four-day charts, and route recuperating medical admissions through off-ledger outpatient observation lounges.",
            "mismatch": "Assign dedicated specialty bed allotments per clinical service so surgical and medical teams share limited inpatient recovery rooms without overcrowding.",
        },
    },

    # =========================================================================
    # A5_Commons_Depletion (mismatch -> A6_Buffer_Cliff_Collapse)
    # =========================================================================
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Solid Tumor Microenvironment Glucose Competition",
        "sentences": [
            "During healthy tissue surveillance, capillary beds deliver ample glucose and oxygen to sustain parenchymal maintenance and patrolling lymphocytes.",
            "Proliferating carcinoma clones inside a poorly vascularized nodule switch to rapid aerobic glycolysis, burning extracellular sugar at tenfold resting rates.",
            "Malignant cells and infiltrating cytotoxic T lymphocytes siphon from the same interstitial sugar supply; collective uptake outstrips sparse capillary delivery.",
            "Interstitial glucose empties across the tumor core, pushing effector T cells into exhaustion as acidic lactate blunts antitumor immunity.",
        ],
        "generic_stall": "Immune surveillance within the solid tumor bed falters severely as local metabolic conditions deteriorate, leaving malignant growth unchecked.",
        "remedies": {
            "stabilize": "Block malignant hexokinase glucose uptake selectively, add metabolic checkpoint agents, and reserve interstitial sugar allotments for infiltrating cytotoxic T lymphocytes.",
            "backfire": "Infuse supplemental systemic dextrose drips, widen ambient plasma sugar by ten percent, and leave malignant glucose uptake free inside tumor beds.",
            "mismatch": "Assay intracellular T-cell glycogen and mitochondrial ATP stores, detect silent metabolic erosion, and mend chronic nutrient drains ahead of exhaustion.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Colonic Mucus Layer Microbial Foraging",
        "sentences": [
            "Plentiful dietary plant polysaccharides keep colonic microbes fermenting luminal fiber while goblet cells maintain a dense inner mucus blanket.",
            "When sustained zero-fiber diets starve luminal bacteria of plant starch, diverse microbial lineages pivot toward grazing host mucin glycans.",
            "Multiple mucinolytic strains strip the colonic gel sheet together as epithelial goblet cells fail to match collective bacterial consumption.",
            "Bare eroded mucosal patches expose colonocytes to luminal flora, sparking intense transmural colitis.",
        ],
        "generic_stall": "Colonic mucosal integrity weakens markedly under dietary imbalance, increasing epithelial susceptibility to luminal injury unless microbial ecology stabilizes.",
        "remedies": {
            "stabilize": "Raise fermentable dietary plant fiber, introduce targeted phages against mucinolytic taxa, and partition luminal carbohydrate niches across colonic flora.",
            "backfire": "Administer oral mucin-rich nutritional broths, widen general gel substrate supply, and permit communal mucinolytic bacterial grazing along colonic walls.",
            "mismatch": "Biopsy colonic goblet-cell mucin granule reserves, inspect deep secretory depletion, and fix chronic synthesis shortfalls ahead of mucosal ulceration.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Placental Twin-To-Twin Vascular Nutrient Draw",
        "sentences": [
            "Supported by separate cotyledon territories, balanced twin gestations divide maternal intervillous oxygen and amino acids cleanly between both fetuses.",
            "Monochorionic pregnancies connect both fetal circulations across deep arteriovenous placental anastomoses pulling from one intervillous pool.",
            "Because unregulated directional shunts let the larger recipient twin siphon circulating blood and nutrients past maternal replenishment, donor inflow starves.",
            "Severe growth restriction and oligohydramnios afflict the donor twin, yet the recipient develops volume overload and cardiac hypertrophy.",
        ],
        "generic_stall": "Fetal growth trajectories diverge sharply across the shared monochorionic placenta, placing both twins at serious obstetric risk.",
        "remedies": {
            "stabilize": "Seal connecting placental anastomoses with fetoscopic laser photocoagulation to divide fetal territories individually and secure separate vascular inflows per twin.",
            "backfire": "Infuse maternal plasma expanders with supplemental nutrient drips to widen total intervillous volume across shared connecting placental vascular anastomoses.",
            "mismatch": "Monitor fetal hepatic glycogen and umbilical venous oxygen stores using Doppler imaging and correct chronic perfusion deficits ahead of hydrops.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Skeletal Muscle Intramuscular Glycogen Exhaustion",
        "sentences": [
            "While paced marathon runners hold submaximal cadence, alternating slow-twitch motor units let capillary glucose replace burned muscle glycogen readily.",
            "After a hard early surge, overlapping fast-twitch and intermediate motor units fire together across working quadriceps compartments.",
            "Unpaced motor units burn local sarcoplasmic glycogen and capillary oxygen beyond liver glucose export, draining intramuscular fuel dry.",
            "Leg carbohydrate pools empty kilometers short of the finish until cramping and involuntary gait breakdown halt running.",
        ],
        "generic_stall": "Locomotor muscle power declines sharply mid-effort despite intact cardiovascular drive, limiting endurance output until metabolic pacing improves.",
        "remedies": {
            "stabilize": "Set opening marathon wattage thresholds, structure motor-unit cadence zones, and ration quadriceps glycogen consumption across every kilometer during early racing.",
            "backfire": "Supply pre-race carbohydrate gels, lift opening wattage ceilings, and permit faster initial surges pulling from the same finite muscle glycogen pool.",
            "mismatch": "Measure deep intramuscular glycogen using spectroscopy, detect silent carbohydrate erosion, and mend chronic recovery shortfalls ahead of late-race mechanical failure.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Bone Marrow Hematopoietic Stem Niche Competition",
        "sentences": [
            "Between daily blood renewals, endosteal marrow niches apportion stem-cell factor and CXCL12 evenly among erythroid, lymphoid, and myeloid progenitors.",
            "Once an acquired mutation gives one myeloid clone a proliferative edge, mutant daughters multiply inside finite trabecular marrow spaces.",
            "Proliferating clonal cells monopolize niche cytokines, oxygen, and osteoblastic docking pockets, outpacing normal quiescence signals across the marrow cavity.",
            "Healthy red-cell and platelet lines lose supportive stroma, though peripheral transfusions continue, plunging the patient into pancytopenia.",
        ],
        "generic_stall": "Normal blood-cell production deteriorates steadily inside the bone marrow cavity, threatening immune defense and oxygen transport.",
        "remedies": {
            "stabilize": "Administer selective clonal kinase blockers to curb mutant progenitor expansion and reserve marrow stromal cytokine shares for healthy hematopoietic lineages.",
            "backfire": "Administer broad nonspecific marrow growth cytokines to widen general niche factor supply across shared trabecular cavities dominated by mutant clones.",
            "mismatch": "Biopsy quiescent hematopoietic stem-cell reserves, spot silent stromal attrition, and mend chronic progenitor loss ahead of severe peripheral cytopenias.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Microglial-Astrocytic Synaptic Glutathione Depletion",
        "sentences": [
            "Resting glial networks balance astrocytic cystine uptake with steady neuronal cysteine supply to keep cortical antioxidant defenses strong.",
            "Persistent misfolded protein plaques activate dense microglia right next to stressed cortical neurons inside an extracellular pocket.",
            "Hyperactive microglia and injured neurons exhaust interstitial cysteine before astrocytic exchangers import fresh cystine across brain capillaries.",
            "Extracellular cysteine drops beneath protective limits even as oxidative lipid injury strips neighboring synaptic membranes.",
        ],
        "generic_stall": "Cortical antioxidant capacity erodes steadily amid persistent neuroinflammation, leaving synaptic membranes vulnerable to oxidative breakdown.",
        "remedies": {
            "stabilize": "Give selective microglial activation blockers, supply neuron-specific cysteine prodrugs, and partition antioxidant precursors away from overactive inflammatory glia.",
            "backfire": "Give oral amino-acid mixes, widen raw circulating cysteine supply, and allow broad microglial consumption across inflamed cortical gray matter.",
            "mismatch": "Measure deep parenchymal glutathione with magnetic resonance spectroscopy, spot hidden redox erosion, and mend chronic drains ahead of cognitive decline.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Retinal Photoreceptor Choroidal Oxygen Draw",
        "sentences": [
            "Every outer retinal rod and cone relies on even oxygen diffusion from a choriocapillaris bed powering continuous visual phototransduction.",
            "Prolonged dark adaptation paired with diabetic capillary thickening elevates outer-retinal ATP demand across tightly packed macular photoreceptors.",
            "Millions of neighboring rods and cones pull choroidal oxygen together, by draining interstitial levels past passive capillary diffusion.",
            "Macular oxygen plunges into hypoxia, leaving pathologic vascular growth signals to impair outer-segment vision.",
        ],
        "generic_stall": "Outer retinal metabolic steadiness deteriorates in diabetic maculopathy, threatening central visual acuity unless oxygen demand is managed.",
        "remedies": {
            "stabilize": "Use peripheral laser photocoagulation, wear mild nocturnal light-masking goggles, and trim outer-rod consumption to apportion choroidal oxygen for macular cones.",
            "backfire": "Schedule intermittent hyperbaric oxygen chambers, lift transient arterial oxygen mildly, and keep peripheral rod consumption free during nocturnal sleep.",
            "mismatch": "Measure deep choroidal capillary reserves using optical coherence angiography, spot quiet microvascular loss, and mend chronic perfusion deficits ahead of vision loss.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Hepatic Portal Amino-Acid Acute-Phase Drain",
        "sentences": [
            "Resting nitrogen metabolism apportions plasma glutamine smoother than stressed trauma states, feeding gut enterocytes and baseline liver synthesis.",
            "Major burn injury triggers heavy hepatic acute-phase protein assembly alongside brisk lymphocyte multiplication across wounded skin and nodes.",
            "Activated hepatocytes and dividing leukocytes strip circulating glutamine where skeletal muscle breakdown fails to match joint visceral consumption.",
            "Plasma glutamine collapses with enterocytes starved of fuel and intestinal barriers leaking bacteria.",
        ],
        "generic_stall": "Systemic nitrogen balance and gut mucosal health deteriorate rapidly after severe thermal trauma, elevating infectious risk.",
        "remedies": {
            "stabilize": "Deliver enteral gut-directed glutamine into feeding tubes, add beta-blockers curbing hepatic hypermetabolism, and apportion circulating nitrogen across visceral organ beds.",
            "backfire": "Deliver supplemental intravenous amino-acid drips into peripheral lines, widen general plasma nitrogen, and let hypermetabolic liver synthesis siphon shared glutamine.",
            "mismatch": "Check intracellular mucosal glutamine stores, detect silent catabolic erosion, and mend chronic nitrogen shortfalls ahead of intestinal barrier failure.",
        },
    },

    # =========================================================================
    # A6_Buffer_Cliff_Collapse (mismatch -> A7_Circular_Deadlock)
    # =========================================================================
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Venous Capacitance Hemorrhagic Shock",
        "sentences": [
            "During everyday posture shifts, capacious splanchnic and splenic veins hold deep blood volume sustaining smooth right-heart filling.",
            "Blunt splenic laceration bleeds arterial blood continuously into the peritoneal cavity following a highway collision.",
            "Sympathetic venoconstriction transfers splanchnic blood into central veins; brachial systolic numbers stay stable across the first full liter of blood loss.",
            "At complete venous emptying, cardiac preload vanishes and arterial pressure plunges into pulseless shock within minutes.",
        ],
        "generic_stall": "Following blunt abdominal trauma, circulatory stability becomes fragile and risks sudden hemodynamic deterioration unless clinical teams intervene.",
        "remedies": {
            "stabilize": "Inspect inferior vena cava ultrasound during triage, check shock-index rises, and stop concealed arterial bleeding with prompt splenic embolization.",
            "backfire": "Defer abdominal ultrasound scans during triage, silence early tachycardia alarms, and maintain routine brachial cuff checks inside trauma bays.",
            "mismatch": "Insert temporary intra-aortic counterpulsation support and stage vasoactive pacing to unlock mutually stalled ventricular pumping and venous return during triage.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Bone Trabecular Calcium Reserve Depletion",
        "sentences": [
            "Skeletal hydroxyapatite provides a huge structural mineral bank partnering with gut absorption to keep nerve-signaling plasma calcium rock flat.",
            "When silent celiac malabsorption and low vitamin D persist over fifteen winters, net urinary and fecal calcium deficits build daily.",
            "Elevated parathyroid hormone dissolves trabecular bone matrix as annual chemistry panels display flat reference serum calcium values.",
            "Once cortical bone thins past mechanical yield limits, ordinary standing weight fractures vertebrae and femoral necks in a single step.",
        ],
        "generic_stall": "Skeletal mineral integrity erodes quietly under chronic malabsorption, placing structural stability in jeopardy until metabolic care starts.",
        "remedies": {
            "stabilize": "Order dual-energy bone densitometry, assay parathyroid hormone levels, and begin gluten removal with vitamin D and calcium repletion right away.",
            "backfire": "Skip skeletal densitometry exams, cancel bone-turnover blood tests, and accept annual ionized plasma calcium printouts sitting inside reference brackets.",
            "mismatch": "Deliver staged exogenous hormone pulses and sequence gut-absorptive conditioning to unlock mutually arrested intestinal uptake and skeletal mineralization right away.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Plasma Bicarbonate Metabolic Acidosis",
        "sentences": [
            "Supported by alveolar ventilation, dissolved plasma bicarbonate absorbs daily metabolic acids to hold arterial pH tightly around seven-point-four.",
            "Untreated diabetic ketoacidosis pours beta-hydroxybutyric acid continuously into extracellular fluid across forty-eight hours of insulin lack.",
            "Because circulating bicarbonate neutralizes incoming ketoacids and brisk breaths vent carbon dioxide, arterial blood pH hovers at seven-point-three-five for hours.",
            "Beneath six milliequivalents of bicarbonate, residual acid quenching vanishes, yet pH plunges into myocardial depression and coma.",
        ],
        "generic_stall": "Acid-base steadiness deteriorates during prolonged ketogenesis, placing cardiac contractility and neurologic clarity in danger without endocrine treatment.",
        "remedies": {
            "stabilize": "Assay serum bicarbonate and anion gap every two hours, infuse continuous insulin into central lines, and halt upstream hepatic ketoacid synthesis.",
            "backfire": "Stretch chemistry lab spacing widely, delay insulin escalation, and continue routine bedside pH checks holding above seven-point-three across ward shifts.",
            "mismatch": "Provide interim mechanical respiratory pacing and stage insulin dosing so stalled ventilatory clearance and cellular glucose uptake restart in ordered steps.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Hepatic Glycogen Fasting Normoglycemia",
        "sentences": [
            "While healthy diners rest between meals, liver cells pack rich glycogen polymers feeding steady sugar to cortex and erythrocytes.",
            "After twenty hours of unplanned fasting during ultra-endurance racing, cerebral and muscular glucose consumption pulls heavily on liver polymers.",
            "Hepatic glycogenolysis breaks down stored granules continuously, so trail fingersticks sit at ninety through afternoon checkpoints.",
            "During hour twenty-one, liver glycogen empties out until plasma glucose dives precipitously into confusion and seizure.",
        ],
        "generic_stall": "Fasting energy balance becomes increasingly precarious during prolonged endurance stress, risking sudden neuroglycopenic impairment.",
        "remedies": {
            "stabilize": "Estimate cumulative caloric burn and blood ketone rises, schedule regular oral carbohydrate feeding, and refill hepatic glycogen ahead of depletion.",
            "backfire": "Check hourly fingerstick glucose numbers alone, cancel scheduled trail feeding, and pause calories as capillary readings hold above seventy.",
            "mismatch": "Sequence exogenous glucagon priming with graded meal delivery to unlock mutually stalled splanchnic perfusion and intestinal sugar transport during racing.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Substantia Nigra Dopaminergic Reserve Loss",
        "sentences": [
            "Between brisk voluntary strides, pigmented midbrain substantia nigra neurons supply abundant striatal dopamine for fluid motor initiation.",
            "Progressive alpha-synuclein clumping kills dopaminergic cell bodies across twelve years of quiet preclinical neurodegeneration.",
            "Surviving nigral axons sprout wider terminal branches and speed tyrosine hydroxylase turnover, preserving brisk clinic finger-tapping exams across years of loss.",
            "Beyond seventy-part nigral attrition, motor control breaks down suddenly, though tremors had never surfaced, bringing rigid bradykinesia.",
        ],
        "generic_stall": "Midbrain motor circuitry degrades slowly across years, threatening voluntary gait and dexterity unless earlier neuroprotective monitoring begins.",
        "remedies": {
            "stabilize": "Order striatal dopamine-transporter imaging, run synuclein seed assays, and launch aerobic training plus upstream proteostasis therapy before tremor appears.",
            "backfire": "Defer specialist neuroimaging, dismiss early anosmia or dream-enactment warnings, and continue routine office finger-tapping examinations during clinic follow-up visits.",
            "mismatch": "Coordinate staged deep-brain stimulation with phased levodopa dosing to break mutual arrest in thalamic gating and basal-ganglia output during clinic visits.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Renal Nephron Mass Hypertrophic Compensation",
        "sentences": [
            "Two healthy kidneys house roughly two million nephrons whose combined clearance capacity easily dwarfs baseline daily nitrogen disposal.",
            "Longstanding uncontrolled hypertension obliterates individual cortical glomeruli quietly across both kidneys over fifteen symptom-free annual clinic checkups.",
            "Intact nephrons expand filtration area before serum creatinine budges, hiding deep cortical scarring behind calm annual laboratory printouts.",
            "Below thirty-part nephron mass, glomerular filtration breaks down rapidly even as uremia and high potassium climb fast.",
        ],
        "generic_stall": "Underlying renal architecture deteriorates quietly under chronic vascular strain, risking sharp progression toward uremia.",
        "remedies": {
            "stabilize": "Tighten blood-pressure control early, measure urinary albumin excretion and cystatin C, and halt ongoing glomerular scarring across both renal cortices.",
            "backfire": "Delay nephrology referral, loosen blood-pressure medication adherence, and accept annual serum creatinine chemistry printouts sitting beneath one-point-two across checkups.",
            "mismatch": "Start temporary extracorporeal ultrafiltration and staged diuretic sequencing to unlock mutually stalled renal perfusion and tubular sodium excretion across nephrons.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Cardiac Sarcoplasmic Reticulum Calcium Storage",
        "sentences": [
            "Every cardiomyocyte sarcoplasmic reticulum holds dense calcium stores releasing crisp systolic transients to drive rhythmic ventricular ejection.",
            "Longstanding aortic valve narrowing and adrenergic drive cause chronic diastolic calcium leakage via phosphorylated ryanodine pores.",
            "Thickened ventricular walls and heightened sympathetic tone conceal sarcoplasmic depletion, by holding clinic echocardiograms at fifty-eight percent ejection.",
            "Past critical calcium depletion, excitation-contraction coupling gives way, leaving acute systolic pump failure to strike within hours.",
        ],
        "generic_stall": "Myocardial contractile mechanics weaken progressively beneath sustained pressure overload, risking sudden circulatory decompensation.",
        "remedies": {
            "stabilize": "Measure global longitudinal strain and myocardial fibrosis markers, schedule prompt aortic valve replacement, and stop chronic sarcoplasmic calcium leakage.",
            "backfire": "Judge care from resting echocardiograms alone, delay valve replacement surgery, and stretch cardiology scan gaps while ejection stays above fifty-five.",
            "mismatch": "Sequence mechanical left-ventricular unloading with staged inotropic priming to unlock mutually stalled coronary filling and sarcomere contraction inside failing chambers.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Adrenal Cortical Steroidogenesis Exhaustion",
        "sentences": [
            "Adrenal zona fasciculata cells pack cytoplasmic cholesterol droplets richer than neighboring tissues, fueling cortisol output across daily physiological stress.",
            "Protracted septic illness and relentless pituitary corticotropin stimulation push adrenal glands to burn cytoplasmic lipid precursors continually.",
            "Basal morning plasma cortisol matches baseline charts where intracellular cholesterol pools shrink invisibly inside cortical cells across intensive care days.",
            "At dry precursor levels, steroid synthesis crashes with refractory catecholamine-resistant shock striking inside hours.",
        ],
        "generic_stall": "Adrenal endocrine steadiness grows precarious during protracted critical illness, raising the threat of sudden vascular collapse.",
        "remedies": {
            "stabilize": "Run dynamic corticotropin stimulation testing, check adrenal lipid depletion, and give stress-dose hydrocortisone while resolving upstream septic inflammation.",
            "backfire": "Skip dynamic corticotropin stimulation exams, trim steroid surveillance, and judge status from morning baseline cortisol assays matching reference brackets.",
            "mismatch": "Infuse interim vasopressin followed by ordered pituitary-adrenal hormone pacing to break mutual arrest in vascular tone and gland perfusion during sepsis.",
        },
    },

    # =========================================================================
    # A7_Circular_Deadlock (mismatch -> A8_Cascading_Spillover)
    # =========================================================================
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Coronary Perfusion And Systolic Ejection Coupling",
        "sentences": [
            "During healthy heartbeats, brisk systolic ejection fills elastic aortas whose diastolic recoil drives oxygenated blood down both coronary arteries.",
            "Prolonged severe bradycardic arrest flattens aortic root pressure and strips myocardial high-energy phosphate reserves.",
            "Subendocardial muscle hinges on oxygenated coronary perfusion for forceful contraction; diastolic coronary flow presupposes systolic pumping to pressurize the aortic root.",
            "Ventricular output and coronary blood flow stay paralyzed near zero, holding intact cardiac valves in electro-mechanical stasis.",
        ],
        "generic_stall": "Cardiac output and coronary arterial flow arrest jointly following severe bradycardia, leaving systemic circulation unrecoverable without external intervention.",
        "remedies": {
            "stabilize": "Raise diastolic coronary pressure with an intra-aortic balloon pump or extracorporeal bypass, then restore coordinated ventricular systolic ejection cleanly.",
            "backfire": "Extend passive bedside watchfulness and withhold mechanical circulatory bypass, leaving stunned myocardium and flaccid aorta to restart on their own.",
            "mismatch": "Enforce regional hemodynamic pressure ceilings and trim skeletal-muscle flow demand, shielding intact lateral walls from injured anterior myocardium.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Bile Salt Synthesis And Vitamin K Absorption",
        "sentences": [
            "Hepatocytes export conjugated bile salts emulsifying dietary lipids, whose intestinal absorption sustains hepatocyte membranes and clotting synthesis.",
            "When severe cholestatic injury halts canalicular bile export, mucosal swelling depletes hepatic vitamin K and lipid-soluble cofactors.",
            "Enterocytes rely on luminal bile micelles to absorb oral fats as injured hepatocytes require absorbed lipid cofactors to rebuild canalicular export carriers.",
            "Luminal lipid uptake and hepatic bile flow freeze motionless, deepening cholestatic bleeding and malabsorption together.",
        ],
        "generic_stall": "Hepatobiliary secretion and intestinal lipid uptake remain jointly depressed after cholestatic injury, worsening coagulopathy until treatment intervenes.",
        "remedies": {
            "stabilize": "Push parenteral intravenous vitamin K into central veins, then give oral conjugated bile-acid replacement to restart hepatobiliary transport and lipid uptake.",
            "backfire": "Maintain high-fat oral meal protocols and prolong standard enteral checks, leaving sluggish bile ducts and gut walls to recover spontaneously.",
            "mismatch": "Drain focal cholestatic bile pockets with firm regional pressure ceilings, stopping injured hepatic lobes from diverting toxic bile into intact lobules.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Diaphragmatic Perfusion And Alveolar Ventilation",
        "sentences": [
            "Powered by brisk gas exchange, vigorous diaphragmatic contraction inflates lungs returning oxygenated arterial blood back to respiratory muscles.",
            "Acute chronic-obstructive exacerbation provokes intense hypercapnic acidosis and alveolar hypoventilation across fatigued inspiratory fibers.",
            "Because acidotic diaphragmatic muscle demands arterial oxygen for inspiratory force, and collapsed alveoli fail without deep bellows motion, both halt jointly.",
            "Minute ventilation and muscle oxygenation stay motionless at baseline, yet carbon dioxide narcosis deepens toward respiratory arrest.",
        ],
        "generic_stall": "Ventilatory mechanics and blood gas exchange deteriorate jointly during acute respiratory fatigue, threatening hypercapnic arrest unless respiratory aid starts.",
        "remedies": {
            "stabilize": "Deliver noninvasive positive-pressure ventilation during acute acidosis to clear carbon dioxide and oxygenate blood, then gradually resume diaphragmatic breathing.",
            "backfire": "Prolong spontaneous breathing trials during acute acidosis and schedule room-air rest windows, giving fatigued diaphragms and alveoli extra time.",
            "mismatch": "Cap regional peak inspiratory pressures during acute acidosis and guard aerated ventral zones, shielding intact alveoli from collapsed dorsal volume.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Insulin Secretion And Pancreatic Beta-Cell ATP Synthesis",
        "sentences": [
            "While normoglycemia prevails, pancreatic islets oxidize glucose readily into ATP, closing potassium pores to release insulin that clears plasma sugar.",
            "After prolonged extreme hyperglycemia, toxic oxidants and free fatty acids poison beta-cell mitochondrial ATP synthesis.",
            "Peripheral tissues lack insulin clearance until beta cells fire, whereas glucotoxic beta cells wait on falling blood sugar to restore mitochondrial ATP.",
            "Blood glucose holds sky-high and endogenous insulin stays arrested until external metabolic intervention breaks stasis.",
        ],
        "generic_stall": "Glucose disposal and endogenous pancreatic insulin release stay jointly suppressed under severe metabolic stress, necessitating decisive endocrine care.",
        "remedies": {
            "stabilize": "Infuse exogenous intravenous insulin across forty-eight hours to clear toxic plasma sugar, then resume endogenous beta-cell mitochondrial secretion smoothly.",
            "backfire": "Extend fasting ward watchfulness and continue oral glucose-dependent secretagogues, expecting stunned pancreatic beta cells to wake up on schedule.",
            "mismatch": "Limit post-meal carbohydrate surges and spread metabolic clearance evenly, shielding intact pancreatic clusters from damaged islet secretory load.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Renal Tubular Sodium Reabsorption And Medullary Osmotic Gradient",
        "sentences": [
            "Between daily fluid shifts, kidneys concentrate urine by pairing ascending-limb salt pumping with slow vasa recta flow held steady by water conservation.",
            "Once severe post-obstructive diuresis hits, torrential dilute fluid flushes deep medullary urea and sodium out of collecting ducts.",
            "Collecting ducts presuppose steep interstitial tonicity to conserve water, while ascending limbs wait on slower tubular flow to rebuild tonicity.",
            "Urine concentration and salt retention stay arrested at zero, though hydration fluids run briskly, risking severe hypernatremia.",
        ],
        "generic_stall": "Renal water conservation and medullary salt balance fail to recover after obstruction relief, exposing patients to severe electrolyte instability.",
        "remedies": {
            "stabilize": "Infuse graded intravenous hypotonic fluids with timed desmopressin dosing to curb tubular washout, then allow ascending limbs to rebuild medullary tonicity.",
            "backfire": "Maintain vigorous free-water diuresis and lengthen passive ward observation gaps, expecting flushed renal tubules to rebuild medullary tonicity spontaneously.",
            "mismatch": "Impose strict single-nephron glomerular filtration ceilings with renin-angiotensin blockade, sparing healthy neighboring cortical nephrons from scarred units diverting excessive solute load.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Thyroid Hormone Activation And Hepatic Deiodinase Expression",
        "sentences": [
            "Normal systemic metabolism hinges on hepatic type-1 deiodinase converting inactive thyroxine into biologically active triiodothyronine across peripheral tissues.",
            "Prolonged critical illness depresses hepatic deiodinase gene transcription while plunging intracellular active triiodothyronine concentrations sharply.",
            "Hepatocytes depend on nuclear triiodothyronine receptor binding to transcribe fresh deiodinase enzyme, while peripheral cells require hepatic deiodinase to synthesize fresh triiodothyronine.",
            "Active thyroid hormone concentration and enzymatic conversion linger mutually dormant at minimal output even as hypothermia persists.",
        ],
        "generic_stall": "Peripheral thyroid hormone activity and hepatic enzymatic conversion stay jointly depressed during prolonged critical illness, slowing metabolic recovery.",
        "remedies": {
            "stabilize": "Administer staged low-dose intravenous triiodothyronine to trigger nuclear hepatic transcription, then transition back onto standard oral thyroxine tablets.",
            "backfire": "Raise inactive oral thyroxine pills steadily and lengthen clinic follow-up intervals, expecting deiodinase-depleted hepatocytes to resume enzymatic conversion.",
            "mismatch": "Segregate inflamed hepatic sectors and trim nonessential hepatically cleared drugs, sparing healthy acini from injured lobules shifting detoxification.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Intestinal Motility And Enteric Microbiome Butyrate Supply",
        "sentences": [
            "Every healthy colon pairs rhythmic smooth-muscle propulsion with anaerobic bacteria whose butyrate fuels colonocytes and serotonin motility signals.",
            "Abdominal surgery paired with broad antibiotics halts colonic transit and empties mucosal short-chain fatty-acid concentrations.",
            "Anaerobic fermenters stall without luminal fiber transit, by leaving energy-starved colonic smooth muscle lacking butyrate cues that restart rhythmic propulsion.",
            "Postoperative bowel loops remain distended and adynamic at rest, leaving vomiting and mucosal thinning to escalate.",
        ],
        "generic_stall": "Colonic propulsion and mucosal metabolic health remain stalled after abdominal surgery, delaying enteral nutrition unless clinicians intervene.",
        "remedies": {
            "stabilize": "Deliver rectal butyrate enemas in phase one, then give prokinetic medication to energize colonocytes and restart rhythmic luminal fiber transit.",
            "backfire": "Prolong strict nil-by-mouth surveillance days and widen gastric suction tubing, giving quiet bowel muscle and starved flora extra recovery time.",
            "mismatch": "Decompress distended colonic segments with firm luminal pressure ceilings, shielding adjoining bowel loops from ischemic cecal wall tension.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Marrow Megakaryocyte Maturation And Endothelial Vascular Integrity",
        "sentences": [
            "Microvascular tight junctions hold tighter than leaky capillaries using platelet sphingosine lipids, and intact marrow sinusoids nurture megakaryocyte budding.",
            "Myeloablative conditioning injures bone marrow sinusoidal lining cells right as circulating platelet counts drop to rock bottom.",
            "Sinusoidal walls fail without platelet trophic lipids where recovering megakaryocytes require sealed sinusoidal walls to bud fresh proplatelets into blood.",
            "Platelet engraftment and vascular sealing freeze together motionless with prolonged bleeding and transfusion demand.",
        ],
        "generic_stall": "Platelet engraftment and microvascular barrier integrity remain jointly delayed after conditioning therapy, prolonging hemorrhagic vulnerability.",
        "remedies": {
            "stabilize": "Supply prophylactic platelet transfusions with endothelial-sealing defibrotide in two phases to mend marrow sinusoids and unlock megakaryocyte budding.",
            "backfire": "Extend passive post-transplant watchfulness and withhold vascular-sealing agents to preserve quiet healing across injured marrow sinusoids and scarce platelets.",
            "mismatch": "Cap transfusion infusion pressures and segregate inflamed venous beds to spare healthy marrow compartments from damaged sinusoidal fluid overload.",
        },
    },

    # =========================================================================
    # A8_Cascading_Spillover (mismatch -> A1_Autocatalytic_Runaway)
    # =========================================================================
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Glomerular Nephron Hyperfiltration Overload",
        "sentences": [
            "During balanced renal function, healthy cortical nephrons divide daily solute filtration easily beneath capillary wall tension ceilings.",
            "Focal segmental sclerosis permanently scars a substantial cluster of deep cortical nephrons in longstanding diabetic kidney disease.",
            "Diverted renal blood flow and full solute flux pour into intact cortical units working at top podocyte pressure; capillary tuft injury spreads in succession.",
            "Progressive waves of nephron scarring sweep across both renal cortices, driving overall kidney clearance toward dialysis.",
        ],
        "generic_stall": "Progressive loss of functional kidney units accelerates across the renal cortex, steadily eroding glomerular filtration unless nephroprotective care begins.",
        "remedies": {
            "stabilize": "Initiate sodium-glucose cotransporter blockade, trim dietary protein intake, and enforce single-nephron pressure ceilings to defend intact glomeruli from diverted solute strain.",
            "backfire": "Initiate renal arteriolar vasodilators, lift dietary protein intake, and channel raw solute flux across intact cortical glomeruli at maximal filtration pressure.",
            "mismatch": "Infuse selective complement blockers, quiet glomerular cytokine signaling, and curb self-fueling innate protease activation across inflamed cortical capillary tufts.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Myocardial Infarct Border-Zone Wall Stress",
        "sentences": [
            "Uniform circumferential shortening divides left-ventricular systolic wall tension across millions of coupled heart sarcomeres during every ejection beat.",
            "When transmural anterior myocardial infarction leaves wide apical scar unable to contract, missing systolic force shifts outward.",
            "Nearby cardiomyocytes operating at maximum sarcomere stretch absorb total missing ejection load as stretch apoptosis stiffens neighboring muscle bands in succession.",
            "Progressive ventricular dilation marches outward from infarcted myocardium until chamber pump failure overtakes the heart.",
        ],
        "generic_stall": "Left-ventricular geometry and contractile power worsen progressively following anterior infarction, heightening heart-failure risk unless loading changes.",
        "remedies": {
            "stabilize": "Give vasodilator afterload reduction, set firm heart-rate ceilings, and trim systemic wall tension to shield nearby myocytes from heightened mechanical transfer.",
            "backfire": "Drop afterload blockers, escalate vigorous beta-agonist inotropes, and compel lateral muscle bands to bear complete pre-infarct systolic ejection load.",
            "mismatch": "Give selective matrix-protease inhibitors, calm regional macrophage signaling, and halt self-fueling inflammatory leukocyte recruitment across injured anterior ventricular myocardial walls.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Hepatic Lobule Portal Detoxification Transfer",
        "sentences": [
            "Organized in thousands of coupled sinusoidal lobules, healthy hepatic acini divide portal venous ammonia and pharmaceutical clearance readily.",
            "Severe acetaminophen overdose causes acute centrilobular necrosis across vulnerable perivenous hepatocytes.",
            "Because portal nitrogen and toxin flux reroutes into intact periportal lobules working at cytochrome maximum, toxic metabolites kill neighboring sectors in turn.",
            "Necrosis sweeps intact hepatic architecture, yet hyperammonemic encephalopathy and fulminant liver failure arrive within days.",
        ],
        "generic_stall": "Hepatic metabolic capacity collapses rapidly following acute toxic injury, elevating systemic ammonia and coagulopathy risk.",
        "remedies": {
            "stabilize": "Curtail portal nitrogen intake, run extracorporeal albumin dialysis, and infuse acetylcysteine to cap toxic metabolic load onto intact hepatic lobules.",
            "backfire": "Maintain high-protein enteral feeds, keep hepatically cleared sedatives active, and funnel portal detoxification load onto shrinking intact hepatic lobules.",
            "mismatch": "Deliver specific macrophage cytokine blockers, calm sinusoidal signaling, and halt self-fueling Kupffer inflammatory activation across injured hepatic vascular beds.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Pulmonary Alveolar Atelectasis Tidal Redistribution",
        "sentences": [
            "While pulmonary surfactant lowers alveolar surface tension globally, each breath inflates dorsal and ventral air sacs gently together.",
            "After severe aspiration pneumonitis strips surfactant, dependent dorsal lung units collapse into solid airless shunts.",
            "Fixed ventilator breath volume pours into aerated ventral alveoli stretched tight toward elastic rupture, tearing neighboring septa until lung compliance collapses.",
            "Aerated lung shrinks into stiff hypoxemia until barotrauma destroys healthy pulmonary parenchyma across upper lobes.",
        ],
        "generic_stall": "Aerated pulmonary compliance declines sharply during severe pneumonitis, deepening arterial hypoxemia unless mechanical ventilation strategy changes.",
        "remedies": {
            "stabilize": "Set six-milliliter tidal breath cutoffs, accept mild hypercapnia, and keep plateau pressure below thirty to defend aerated ventral air sacs.",
            "backfire": "Hold baseline minute-ventilation volumes steady, raise airway delivery pressures, and route displaced airflow into aerated ventral air sacs across every breath.",
            "mismatch": "Administer selective neutrophil elastase blockers, blunt alveolar protease amplification, and halt spreading inflammatory wall digestion inside inflamed ventral lung tissue.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Skeletal Tendon Fascicle Tensile Rupture",
        "sentences": [
            "Between explosive running push-offs, bundled Achilles collagen fascicles distribute tendon load easily across wide elastic cross-sectional tissue.",
            "Once repetitive hill sprinting snaps worn medial collagen bundles mid-stride, intact lateral fibers absorb the immediate mechanical shortfall.",
            "Plantarflexion tension concentrates on lateral fascicles stretched close to yield strength, snapping neighboring bundles across consecutive running strides.",
            "Narrow medial tears race across full tendon width, though stride power barely rose, ending in complete surgical avulsion.",
        ],
        "generic_stall": "Achilles tendon mechanical integrity worsens sharply after localized medial tearing, threatening total mechanical failure unless loading stops.",
        "remedies": {
            "stabilize": "Tighten protective ankle plantarflexion braces, curtail weight-bearing strain promptly, and shield lateral tendon fascicles from heavy tension transfer during recovery.",
            "backfire": "Tape the ankle lightly, continue competitive sprint training, and make lateral collagen fibers carry total push-off tension across daily strides.",
            "mismatch": "Give local cold compression, deliver antiprotease modulators, and quiet self-fueling inflammatory collagenase discharge inside the injured tendon sheath during recovery.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Pancreatic Islet Beta-Cell Secretory Burnout",
        "sentences": [
            "Hundreds of thousands of pancreatic islets divide post-meal insulin secretion easily beneath endoplasmic protein-folding ceilings across healthy glands.",
            "Autoimmune T-cell infiltration destroys initial cohorts of pancreatic islets across gland tails and central bodies over several months.",
            "Systemic glycemic demand shifts onto surviving islets synthesizing at secretory maximum before stress apoptosis kills neighboring clusters in sequence.",
            "Endogenous beta-cell mass collapses swiftly even as borderline glucose intolerance becomes absolute lifelong insulin dependence.",
        ],
        "generic_stall": "Endogenous insulin reserve declines steadily once islet injury starts, eroding glycemic steadiness unless remaining pancreatic beta cells receive protection.",
        "remedies": {
            "stabilize": "Initiate low-dose basal insulin, pace low-glycemic meals, and cut secretory load transfer onto surviving pancreatic islet clusters across the gland.",
            "backfire": "Prescribe maximal oral insulin secretagogues, keep rich carbohydrate diets, and make surviving islets shoulder full systemic insulin output across the gland.",
            "mismatch": "Deliver selective T-cell receptor modulators, dampen islet cytokine signaling, and quiet self-fueling autoimmune leukocyte recruitment across the inflamed gland.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Intestinal Villus Epithelial Barrier Breakdown",
        "sentences": [
            "Every continuous jejunal enterocyte sheet divides nutrient absorption and luminal osmotic shear across sealed mucosal junctions.",
            "Focal mesenteric hypoperfusion sloughs epithelial cells off initial patches of proximal jejunal villus tips.",
            "Luminal osmotic flux and fluid shear concentrate on bordering enterocytes stretched at tight junctions, by detaching neighboring mucosal sheets into broad ulceration.",
            "Ulceration widens across formerly healthy bowel segments, leaving protein-losing enteropathy and bloodstream endotoxin entry.",
        ],
        "generic_stall": "Jejunal mucosal barrier integrity degrades progressively following focal ischemia, elevating systemic infection risk unless luminal stress eases.",
        "remedies": {
            "stabilize": "Pause hyperosmolar enteral feeds, infuse iso-osmolar trophic drips, and cap absorptive shear across bordering jejunal epithelial columns inside the bowel.",
            "backfire": "Resume high-calorie hyperosmolar tube feeding, keep luminal flow high, and route daily caloric intake across intact villus columns inside the bowel.",
            "mismatch": "Administer mucosal TNF receptor blockers, blunt crypt cytokine signaling, and quiet self-fueling inflammatory leukocyte infiltration inside the injured bowel.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Motor Unit Axonal Collateral Sprouting Exhaustion",
        "sentences": [
            "Spinal anterior-horn motor neurons innervate smaller fiber groups than overworked branches, keeping axonal transport readily paced.",
            "Post-viral poliomyelitis permanently eliminates substantial cohorts of lumbar anterior-horn neurons serving quadriceps muscles.",
            "Surviving motor axons sprout terminal branches where orphaned muscle fibers lie, stretching giant motor units past transport reach until cohorts exhaust sequentially.",
            "Progressive muscular weakness marches across surviving limbs with ambulatory power fading year by year.",
        ],
        "generic_stall": "Neuromuscular strength fades progressively in previously recovered limbs, threatening ambulatory independence unless daily motor-unit loading changes.",
        "remedies": {
            "stabilize": "Fit lightweight orthotic braces, adopt submaximal pacing intervals, and trim contractile demand across enlarged lumbar quadriceps motor units.",
            "backfire": "Prescribe maximal-resistance squats, maintain daily high-load sets, and compel surviving lumbar motor axons to bear pre-illness quadriceps power.",
            "mismatch": "Deliver neuroprotective anti-excitotoxic blockers, calm spinal glutamate signaling, and halt self-fueling calcium toxicity along stressed lumbar anterior horns.",
        },
    },
]
