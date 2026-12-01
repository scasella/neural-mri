"""Chemical & Thermal Process Engineering native-mechanics case bank (8 archetypes x 8 cases = 64)."""

from __future__ import annotations

from typing import Any

DOMAIN_MENU: list[str] = [
    "Inject cold quench fluid, dilute reactant concentration, or expand jacket cooling to break accelerating thermal conversion.",
    "Throttle fresh feed rates and maintain upstream surge holdup so packed stages complete separation without internal flooding.",
    "Trim valve gain steps and incorporate upstream feed sensors so thermal controls adjust smoothly across transport delays.",
    "Verify product purity through direct laboratory chromatography and bind batch release to multiple independent assay readings.",
    "Assign metered utility quotas to each process train and install flow orifices limiting draws from shared plant headers.",
    "Measure neutralizing reserve or catalyst activity directly and match continuous replenishment rates to chronic chemical consumption.",
    "Enforce a strict valve-opening sequence backed by timed interlock overrides that vent mutually blocked process loops.",
    "Install train isolation trips and flare excess feed locally rather than dumping full thermal loads onto parallel units.",
]

CASES: list[dict[str, Any]] = [
    # =========================================================================
    # A1_Autocatalytic_Runaway (8 cases)
    # =========================================================================
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Exothermic Nitration CSTR Vessel",
        "sentences": [
            "Continuous stirred aromatic nitration reactors maintain fifty degrees Celsius with refrigerated brine pumping rapidly around external cooling coils.",
            "Silt fouling in the brine inlet header trimmed effective heat-transfer area mid-afternoon during peak nitric-acid charging.",
            "Higher broth temperature accelerates Arrhenius nitration kinetics steeply, releasing reaction enthalpy past coil cooling capacity and lifting vessel temperatures higher each minute.",
            "Violent liquid boiling bursts the overhead rupture disk, discharging thick brown nitrogen-oxide fumes down the plant flare stack.",
        ],
        "generic_stall": "Aromatic nitration vessel operating conditions have turned unstable and reactor yields are failing quality targets across shifts.",
        "remedies": {
            "stabilize": "Open supplemental brine bypass valves and flood the nitration reactor with chilled inert solvent so incoming acid concentration drops and rising reaction heat arrests.",
            "backfire": "Pre-warm incoming aromatic charge through the jacket economizer and step up concentrated nitric acid dosing with brisk agitation so batch conversion finishes early.",
            "mismatch": "Cut fresh aromatic charge pump speed matching bottom discharge flow and stage excess reagent in feed surge drums until vessel stage residence steadies.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Free-Radical Styrene Polymerization Kettle",
        "sentences": [
            "Helical ribbon agitators sweep viscous monomer over chilled steel walls to hold uniform molecular weight in bulk styrene kettles.",
            "A weighing slip added twenty percent extra benzoyl peroxide initiator to a warm summer batch right upon charge completion.",
            "Thickening polymer chains immobilize radical termination encounters yet propagation keeps liberating enthalpy, warming the viscous core far past wall conduction removal.",
            "Solidifying gel climbs above design vessel pressure, shearing agitator blades and forcing urgent steam-quench dumping into catch basins.",
        ],
        "generic_stall": "Styrene polymerization kettle performance has degraded during batch runs and resin batches are encountering severe thermal excursions.",
        "remedies": {
            "stabilize": "Dose phenolic inhibitor rapidly down the agitator vortex and dilute styrene charge with chilled ethylbenzene solvent to arrest rapid radical growth.",
            "backfire": "Shift wall jackets to tempered heating fluid and inject a supplemental peroxide booster with reduced solvent dilution to push conversion past ninety-eight percent.",
            "mismatch": "Cut fresh styrene intake to the batch kettle and stage arriving monomer drums in feed holding bays until active polymerization clears peak viscosity.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Lithium-Ion Pouch Cell Thermal Stack",
        "sentences": [
            "Formation chambers cycle fresh lithium-ion pouch stacks under gentle current ramps as dielectric oil plates carry away resistive heat.",
            "A microscopic copper burr pierced a polyolefin separator sheet in the middle module during high-rate charge acceptance testing.",
            "Short-circuit heating shrinks adjacent separator pores and breaks carbonate electrolyte down into flammable vapor and cathode oxygen, igniting deeper thermal breakdown across stacked foils.",
            "Vented flammable vapor flashes across the formation rack, charring the battery pack ahead of sprinkler activation.",
        ],
        "generic_stall": "Battery formation chamber cells are exhibiting unexpected thermal irregularities and module rejection rates have risen sharply.",
        "remedies": {
            "stabilize": "Open chilled dielectric coolant sprays onto the formation rack and trip stack charging contactors so internal cathode decomposition quenches across stacked battery layers.",
            "backfire": "Trim formation soak intervals and step up charging current across adjacent cell stacks under tighter test-cycle timers to drive electrode conditioning to completion rapidly.",
            "mismatch": "Park newly assembled pouch modules in dry staging racks and cut active formation tray occupancy so cooling plates finish conditioning existing battery packs.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Hydrogen Peroxide Storage Tank Decomposition",
        "sentences": [
            "Passivated aluminum tanks keep seventy-percent hydrogen peroxide stable at ambient temperatures under continuous nitrogen headspace sweeps.",
            "A rusted carbon-steel transfer hose introduced dissolved iron ions to the bulk vessel during morning railcar unloading.",
            "Iron-catalyzed cleavage splits peroxide into oxygen gas and scalding steam, warming bulk liquid and multiplying decomposition velocity across the tank volume.",
            "Violent oxygen foaming lifts the roof vent lid and shoots hot vapor jets high over the chemical yard.",
        ],
        "generic_stall": "Concentrated hydrogen peroxide storage tanks are showing anomalous pressure drift and bulk chemical stability has declined.",
        "remedies": {
            "stabilize": "Flood the contaminated aluminum tank through deionized quench headers and dose stannate chelants into the sump while opening roof relief vents.",
            "backfire": "Hold nitrogen headspace blanketing pressure higher and close auxiliary tank vents while warming the transfer header to pump concentrated peroxide toward production lines.",
            "mismatch": "Cut railcar unloading pump speeds feeding the tank yard and hold arriving peroxide totes in dry receiving bays until active lots clear purity.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Acid-Catalyzed Ester Hydrolysis Batch Tank",
        "sentences": [
            "Lined fiberglass vessels keep anhydrous methyl-ester product stable at room temperature over multi-week specialty blending runs.",
            "A split gasket on the roof breather valve let humid coastal air condense water droplets onto warm ester surfaces.",
            "Water cleaves ester bonds into free carboxylic acid, and climbing proton levels catalyze brisker bond cleavage while liberating heat that speeds hydrolysis further.",
            "Six hours onward the sealed batch turns harshly corrosive, boiling volatile methanol vapor out the overhead relief port.",
        ],
        "generic_stall": "Specialty ester blending vessels are suffering unexpected purity loss and off-specification batches have disrupted plant shipments.",
        "remedies": {
            "stabilize": "Pump chilled sodium-carbonate neutralizing slurry into the ester tank and open external recirculation brine coolers so accelerating acidic bond cleavage halts promptly.",
            "backfire": "Heat the external recirculation coil to boil entrained moisture overhead through the condenser with faster agitator blade speed through the blending batch.",
            "mismatch": "Meter fresh ester transfer rates to the blending tank and stage incoming synthesis lots in dry holding drums until finished batches pass titration.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Fluidized-Bed Polyethylene Agglomeration Dome",
        "sentences": [
            "High-velocity recycle gas cooled via external fin exchangers suspends fine catalyst granules evenly in gas-phase ethylene domes.",
            "Static charge pulled polymer fines against a distributor wall zone, creating an insulated hot patch beside active catalyst sites.",
            "Trapped reaction enthalpy softens nearby polyethylene pellets into sticky clumps snaring extra catalyst and blocking cooling gas paths, fusing thicker molten slabs every minute.",
            "Heavy solid resin sheets collapse over the distributor grid, halting the dome for three weeks of manual clearing.",
        ],
        "generic_stall": "Gas-phase polyethylene dome operations have grown erratic and resin discharge uniformity has deteriorated noticeably.",
        "remedies": {
            "stabilize": "Inject carbon-monoxide catalyst kill gas through the recycle loop and boost condensing-mode cooling liquid to arrest molten resin agglomeration across the dome.",
            "backfire": "Step up ethylene monomer partial pressure and trim inert diluent gas ratios under elevated reactor bed temperatures to maximize hourly resin output across the dome.",
            "mismatch": "Cut fresh catalyst feeder screw speed matching resin discharge rate and hold dry powder lots in feed hoppers until bed pressure steadies.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Sodium Hypochlorite Bleach Storage Vessel",
        "sentences": [
            "Shaded titanium-lined tanks hold commercial fifteen-percent bleach cool below twenty degrees Celsius at chlor-alkali terminals.",
            "An offline plate-cooler chiller left southern tank walls baking under midday sun as fresh concentrated liquor arrived off synthesis cells.",
            "Warmed hypochlorite breaks down into sodium chlorate and oxygen gas while liberating enthalpy, driving bulk liquor temperatures upward and multiplying gas evolution exponentially.",
            "Foaming bleach surges up the standpipe, cracking flange gaskets and forcing urgent caustic scrubbing across the loading yard.",
        ],
        "generic_stall": "Terminal bleach storage vessels are losing active chlorine strength rapidly and tank-farm venting alarms are occurring frequently.",
        "remedies": {
            "stabilize": "Dilute the warm hypochlorite heel with chilled soft water and expand titanium plate-cooler brine flow so climbing thermal bleach breakdown arrests promptly.",
            "backfire": "Raise incoming bleach concentration off synthesis cells to offset strength decay while closing tank roof vents to hold dissolved chlorine in solution.",
            "mismatch": "Stage incoming chlor-alkali synthesis batches in cooled receiving vessels and pace transfer pumps to active storage tanks proportionally as railcars load out.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Coal-Silo Spontaneous Oxidation Bed",
        "sentences": [
            "Tall concrete power-station silos discharge crushed sub-bituminous coal evenly under steady first-in-first-out funnel withdrawal.",
            "Extended turbine maintenance idled a filled silo over three weeks as humid air seeped upward through worn slide gates.",
            "Moisture absorption warms fine coal dust in stagnant pockets, speeding exothermic air oxidation whose growing enthalpy dries and oxidizes surrounding layers progressively brisker.",
            "Smoldering pockets break into open combustion over the upper cone, sending carbon monoxide into the crusher tower.",
        ],
        "generic_stall": "Coal bunker thermal monitors are reporting abnormal heating trends and fuel-handling reliability has deteriorated across storage silos.",
        "remedies": {
            "stabilize": "Purge the silo headspace continuously through inert carbon-dioxide headers and seal bottom slide-gate leaks while drawing warm coal to wet quench pits.",
            "backfire": "Start upper silo exhaust blowers and crack bottom slide gates wider with forced draft to pull cooling ambient air through the coal column.",
            "mismatch": "Store arriving railcar coal deliveries in outdoor compacted yard piles and hold active concrete silo fill strictly at daily bunker firing volume.",
        },
    },
    # =========================================================================
    # A2_Congestion_Thrashing (8 cases)
    # =========================================================================
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Packed Fractional Distillation Column",
        "sentences": [
            "Structured stainless packing rings separate light naphtha and heavy kerosene sharply under balanced vapor upflow and downward liquid reflux.",
            "Refinery schedulers raised crude charge forty percent above rated flow and opened reboiler steam wide to chase extra daily distillate.",
            "Excess vapor velocity suspends foaming liquid in packing voids so droplets lift, condense, and drop down the same rings repeatedly without separating.",
            "Overhead product purity collapses and net distillate export drops forty percent short of plan despite maximum steam usage.",
        ],
        "generic_stall": "Fractional distillation overhead purity has dropped steeply and refinery separation rates are trailing scheduled output.",
        "remedies": {
            "stabilize": "Cut fresh crude charge back to rated tower hydraulics and store surplus feedstock in tankage so packed stages clear trapped liquid and restore purity.",
            "backfire": "Widen reboiler steam valves and increase hot crude flow to the column base with higher reflux pumping to force suspended liquid overhead fast.",
            "mismatch": "Trim reboiler steam-valve step gain and install inlet feed-temperature probes so column heat pacing stays smooth across every refinery tower transport lag.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Twin-Screw Polymer Extruder Barrel",
        "sentences": [
            "Twin-screw compounding extruders melt and pelletize nylon cleanly under gravimetric feeding matched to downstream die-plate discharge velocity.",
            "Night-shift crews bumped gravimetric feeders upward sharply to work off custom automotive resin orders ahead of weekend maintenance.",
            "Compacted resin chokes the melting zone so screw flights shear and melt stalled plastic in place rather than advancing polymer out die holes.",
            "Finished pellet tonnage falls sharply below daily schedule as frictional torque scorches degraded nylon in the barrel.",
        ],
        "generic_stall": "Polymer compounding pellet output has dropped markedly while extruder barrel drive amps remain elevated across runs.",
        "remedies": {
            "stabilize": "Lower gravimetric feeder speeds back to rated die-plate capacity and hold surplus resin bags in hopper bins until barrel torque eases.",
            "backfire": "Boost twin-screw shaft speed and feed heavier pellet tonnage into the throat hopper under elevated die pressure to clear stalled nylon rapidly.",
            "mismatch": "Trim barrel-heater controller gain steps and incorporate inlet pellet moisture measurements so heating zones adjust smoothly across twin-screw transit lags.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Continuous Disk-Stack Centrifuge Clarifier",
        "sentences": [
            "Bioprocess harvesting suites clarify yeast fermentation broth cleanly as separated solids eject smoothly through peripheral bowl nozzles.",
            "Production leads doubled slurry feed pumping off two parallel fermenters into a single disk-stack clarifier ahead of Friday sanitation.",
            "Dense yeast cake packs tight across narrow disk channels, tripping frequent automatic bowl flushes that dump clouded broth into the recycle tank.",
            "Harvested supernatant volume sinks to a third of normal output as technicians spend whole shifts spinning recycled slurry.",
        ],
        "generic_stall": "Broth clarification yields have fallen sharply across bioprocess harvesting runs and downstream filtration lines sit starved.",
        "remedies": {
            "stabilize": "Cut slurry feed pump flow to clean nozzle solids discharge limits and store surplus broth in chilled harvest tanks so bowl separation clears.",
            "backfire": "Shorten automatic bowl-flush timers and open feed bypass valves with elevated slurry pumping rates to cycle remaining fermenter broth through clarifiers fast.",
            "mismatch": "Smooth centrifuge speed commands across rolling turbidity averages and install inlet optical solids sensors so bowl adjustments pace calmly across every feed shift.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Fluidized Catalytic Cracker Riser Standpipe",
        "sentences": [
            "Refinery catalytic crackers turn heavy gas oil into high-octane gasoline vapor under even regenerated catalyst flow down vertical standpipes.",
            "Unit engineers opened the regenerated catalyst slide valve wide while pushing extra heavy feedstock to capture strong summer fuel spreads.",
            "Excess powder forms collapsing dense slugs in the riser that choke upward lift steam and tumble catalyst downward ahead of complete cracking.",
            "Gasoline yield plunges well short of daily plan as main blowers labor against violently pulsing riser pressure.",
        ],
        "generic_stall": "Catalytic cracker gasoline output has deteriorated sharply and riser transport stability is failing shift specifications.",
        "remedies": {
            "stabilize": "Cut heavy oil feed intake and narrow catalyst slide-valve openings to hold dilute riser density in clean pneumatic transport limits.",
            "backfire": "Open the regenerated catalyst slide valve wider and inject supplemental heavy gas oil with stronger lift steam to force compacted powder upward.",
            "mismatch": "Trim regenerator air-blower gain steps and fold inlet coke-on-catalyst probe trends into gradual thermal trims across fluidized bed residence times.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Rotary Vacuum Drum Filter Cake Wash",
        "sentences": [
            "Hydrometallurgical leach mills dewater mineral pulp evenly across rotating cloth-covered vacuum drums dipping through shallow slurry troughs.",
            "Mill leads opened thickener underflow gates wide to drain stockpiled ore pulp into the single active drum trough.",
            "Fine clay blinds woven filter pores rapidly, triggering constant compressed-air blowbacks that wash wet mud off the cloth into the trough.",
            "Dry filter-cake tonnage sinks near zero despite vacuum pumps and scraper blades working full tilt all shift.",
        ],
        "generic_stall": "Mineral dewatering drum output has dropped precipitously and downstream kiln drying lines lack steady dry-cake feed.",
        "remedies": {
            "stabilize": "Stage excess leach pulp in the thickener surge tank and cut trough inflow rates so thin permeable filter cake builds cleanly across cloth.",
            "backfire": "Boost drum rotation speed and widen thickener underflow gates with deeper trough levels to sweep heavier mineral slurry over the vacuum cloth.",
            "mismatch": "Trim wash-spray valve gain adjustments and fold inlet slurry-density probe readings into smooth drum vacuum settings across trough retention intervals.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Reverse-Osmosis Desalination Spiral Module",
        "sentences": [
            "Coastal desalination trains extract municipal drinking water reliably as saline cross-flow sweeps concentrated brine off spiral membrane leaves.",
            "Water dispatchers ramped high-pressure feed pumps sharply above design flux to combat a dry summer reservoir dip.",
            "Concentrated salt layers polarize along membrane spacers, tripping automated high-pressure permeate flushes every twenty minutes that waste newly purified drinking water.",
            "Net freshwater export drops far below daily targets as electrical power spent per cubic meter climbs sharply.",
        ],
        "generic_stall": "Desalination membrane permeate export has dropped below daily municipal targets while pumping energy costs keep climbing.",
        "remedies": {
            "stabilize": "Cut high-pressure feed pumps back to rated membrane flux and hold raw intake seawater in pretreatment basins until spacer differential clears.",
            "backfire": "Boost feed-pump discharge pressure higher and shorten automated flush timers under elevated flux targets to force brackish water across spiral elements swiftly.",
            "mismatch": "Lower antiscalant dosing gain steps and feed intake conductivity readings into calm pump-pressure trims across coastal seawater pipe transit lags.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Batch Pharmaceutical Fluid-Bed Dryer",
        "sentences": [
            "Warm filtered air fluidizes damp tablet granulations evenly under clean exhaust filter bags in pharmaceutical drying suites.",
            "Production planners packed oversized wet charges into the dryer bowl to avoid scheduling an extra weekend granulation shift.",
            "Heavy damp powder blinds overhead exhaust filter socks quickly, sparking constant pneumatic pulse-shaking cycles that kill lift airflow and collapse the wet bed.",
            "Batch drying durations triple as damp clumps fail residual moisture checks across three consecutive shifts.",
        ],
        "generic_stall": "Pharmaceutical granulation drying runs are missing moisture endpoints and tablet compression suites face repeated supply delays.",
        "remedies": {
            "stabilize": "Cut wet granulation charges back to rated dryer bowl volumes and stage surplus damp trays in climate-controlled carts so active beds fluidize cleanly.",
            "backfire": "Boost inlet blower speed and tighten pneumatic filter-shake frequency under higher air pressure to force airflow through oversized wet granulation beds rapidly.",
            "mismatch": "Trim air-heater damper step sizes and feed intake ambient humidity probes into smooth exhaust drying curves across pharmaceutical granulation bed lags.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Continuous Industrial Crystallization Pan",
        "sentences": [
            "Refined sugar vacuum pans grow uniform commercial crystals reliably in gentle syrup supersaturation bands.",
            "Shift crews cracked concentrated liquor valves wide to recover lost evaporator hours, crowding the vacuum pan with heavy syrup.",
            "Excess supersaturation nucleates clouds of tiny false grain that crews dissolve using live steam washes, resetting crystal growth over and over.",
            "Finished sugar crystal harvest tumbles far short of shift quota as pan steam demand hits peak levels.",
        ],
        "generic_stall": "Vacuum pan sugar crystal yield has fallen off pace and uniform commercial grain output has declined noticeably.",
        "remedies": {
            "stabilize": "Lower thick-syrup inflow back to metastable growth bounds and store surplus evaporated liquor in heated staging tanks until active pans drop.",
            "backfire": "Open thick-syrup feed gates wider and boost live steam-wash pulses with faster pan charging to push heavy liquor batches through crystallization.",
            "mismatch": "Lower vacuum-condenser valve gain steps and anchor syrup dosing to inlet refractometer probes across sugar pan circulation transit times.",
        },
    },
    # =========================================================================
    # A3_Delayed_Oscillation (8 cases)
    # =========================================================================
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Long-Line Heat Exchanger Steam Control",
        "sentences": [
            "Refinery crude preheat exchangers warm incoming oil cleanly using shell-side steam governed by outlet pipe temperature sensors.",
            "A relocated thermocouple sat ninety meters past the exchanger shell, introducing a wide transit gap paired with aggressive valve gain.",
            "Cool probe signals drive the steam valve wide open; scalding oil arrives down the pipe and commands hard closure that chills incoming oil next.",
            "Crude furnace inlet heat flips back and forth from tube-coking hot bursts to sluggish cold waves.",
        ],
        "generic_stall": "Crude preheat outlet temperatures have grown unstable and downstream distillation furnace operations are encountering steady thermal upsets.",
        "remedies": {
            "stabilize": "Cut steam-valve proportional gain in half and add an oil-flow and exchanger-exit thermometer so steam trims pace smoothly across pipe transit.",
            "backfire": "Tighten the outlet thermostat deadband and boost steam-valve actuator travel under sharp proportional gain so thermal deviations receive swift full correction.",
            "mismatch": "Pull crude grab samples for laboratory asphaltene and sediment assays and base shift release on fouling audits and pipe heat logs.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Inline Acid-Neutralization Mixing Flume",
        "sentences": [
            "Chemical plant effluent flumes neutralize acidic washings smoothly by metering dilute caustic soda over baffled mixing weirs.",
            "An effluent pH electrode mounted sixty meters past a slow holding trough drove high-gain dosing pumps reacting sharply to every tenth-unit drift.",
            "Acidic effluent passing the distant electrode drives caustic pumps to maximum stroke; over-dosed alkali hits the probe downstream and shuts pumps completely dry.",
            "Harsh caustic pH eleven spikes alternate sharply with acidic pH three troughs across the permit outfall.",
        ],
        "generic_stall": "Effluent neutralization discharge chemistry is failing environmental stability bands and treatment operators struggle to hold target acidity.",
        "remedies": {
            "stabilize": "Trim caustic pump gain steps and install an influent acidity probe ahead of the mixing weir to smooth dosing across trough travel.",
            "backfire": "Tighten outlet pH alarm deadbands and step caustic pump stroke rates upward under crisp sensitivity so distant electrode shifts drive rapid swings.",
            "mismatch": "Verify outfall water chemistry via laboratory dissolved-metal and organic carbon assays plus inline acidity traces ahead of permitted batch discharge.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Cement Rotary Kiln Clinker Burner",
        "sentences": [
            "Rotary cement kilns sinter limestone meal into hard clinker nodules under even fourteen-hundred-degree coal burner flame profiles.",
            "Thick kiln dust dimmed optical pyrometers, spacing burning-zone updates far past real brick heat as fuel lances stepped coal feed sharply.",
            "Cool outdated traces ramp coal injection hard, fusing sticky clinker rings down the kiln and forcing abrupt fuel cuts that drop raw chalk into the cooler.",
            "Rotary discharge swings repeatedly between fused glassy boulders and soft under-cooked chalk every two hours.",
        ],
        "generic_stall": "Rotary kiln clinker quality has turned inconsistent and downstream cement-grinding mills are receiving off-specification nodules.",
        "remedies": {
            "stabilize": "Widen kiln heat averaging over twenty-minute windows and cut coal-lance steps anchored to preheater gas oxygen analyzers so burning zones stay uniform.",
            "backfire": "Shorten pyrometer averaging intervals and expand coal-burner ramp limits under crisp step commands so cool optical traces receive swift full firing heat.",
            "mismatch": "Run X-ray diffraction free-lime tests on cooled clinker nodules and base kiln shift release grades on concrete strength tests and finished cement assays.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Fermentation Broth Dissolved-Oxygen Sparger",
        "sentences": [
            "Antibiotic bioreactors sustain healthy aerobic cultures by balancing sterile air sparging against microbial oxygen demand.",
            "Protein biofilm thickened across the dissolved-oxygen membrane, slowing probe signals well past broth uptake as air blowers held high proportional gain.",
            "Tardy low-oxygen traces ramp compressor airflow hard, whipping broth into overflowing foam ahead of tardy high traces that chop airflow and starve bacteria.",
            "Broth aeration lurches between violent foam eruptions and oxygen-starved culture stalls across the production batch.",
        ],
        "generic_stall": "Aerobic fermentation broth aeration has become erratic and antibiotic titers are falling well short of production specifications.",
        "remedies": {
            "stabilize": "Cut air-compressor gain steps and install clean off-gas mass-spectrometer oxygen probes to pace sparger adjustments calmly across membrane lags.",
            "backfire": "Tighten dissolved-oxygen deadbands and expand compressor ramp velocity under aggressive tuning so dips on the fouled membrane trigger maximum airflow.",
            "mismatch": "Verify active antibiotic potency via hourly liquid chromatography assays and base batch harvest clearance on impurity profiles and aeration logs.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Multi-Zone Glass Annealing Lehr",
        "sentences": [
            "Float-glass annealing tunnels cool molten ribbons slowly along graded radiant heater zones to relieve internal stress without warping sheets.",
            "Heavy alumina protective sleeves insulated zone thermocouples, slowing ribbon heat detection far past line travel as thyristor relays switched banks abruptly.",
            "Stale cool traces fire radiant heaters full blast; overheated ribbons reach the next zone and provoke hard shutoffs that chill following segments into cracks.",
            "Brittle shattered panes and sagging heat-warped sheets appear in repeating waves down the continuous float conveyor.",
        ],
        "generic_stall": "Annealed float-glass sheets are showing alternating optical distortion and edge fracture across continuous furnace lines.",
        "remedies": {
            "stabilize": "Cut radiant-bank power step increments and pair entrance pyrometers with ribbon thickness gauges so heater modulation stays smooth across thermal lag.",
            "backfire": "Drop heater deadbands and switch thyristor banks to full on-off cycling under rapid relay updates once sleeved thermocouples drift off target.",
            "mismatch": "Inspect cooled glass sheets under cross-polarized optical stress scanners and base shift quality grades on destructive fracture tests and optical flatness.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Ammonia Refrigeration Evaporator Expansion Valve",
        "sentences": [
            "Cold-storage ammonia evaporators chill blast-freezer coils evenly under thermal expansion valves matching liquid ammonia flow to room heat load.",
            "Thick frost buildup insulated the suction-line bulb, slowing superheat response well past boiling shifts alongside oversized quick-opening valve plugs.",
            "Stale warm bulb pressure throws the oversized valve wide open, flooding liquid ammonia down suction headers until tardy cold slugs slam the valve dry.",
            "Wet-compressor liquid slugs and warm frost-melting spells repeat cyclically inside cold-storage evaporator coils.",
        ],
        "generic_stall": "Cold-storage refrigeration coil temperatures are fluctuating widely and ammonia compressors face recurring stability alarms.",
        "remedies": {
            "stabilize": "Install smaller proportional valve plugs and pair fast suction-pressure cues with room-load thermometers to pace ammonia injection calmly.",
            "backfire": "Tighten valve superheat spring tension and install wider high-flow seats with stiff springs so lagging suction-bulb traces drive brisk strokes.",
            "mismatch": "Audit stored food core temperatures via calibrated handheld insertion probes and grade cold-room shifts on multi-point cargo thermal logs.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Paper-Mill Pulp Consistency Dilution Loop",
        "sentences": [
            "Kraft paper mills hold uniform sheet weight by diluting dense wood-pulp stock using white water ahead of the forming headbox.",
            "An optical consistency meter sitting fifty meters past the dilution tee introduced a long pipe transit lag paired with sharp valve tuning.",
            "Outdated thick-pulp signals swing dilution valves wide open, thinning stock into watery waves that trigger hard valve closure and dump heavy clumps onto screens.",
            "Weak tearing paper webs alternate with overweight stiff bands along successive finished kraft jumbo reels.",
        ],
        "generic_stall": "Paper machine sheet basis weight has grown erratic and finished kraft rolls are failing uniformity tolerances.",
        "remedies": {
            "stabilize": "Halve dilution-valve gain steps and combine chest-agitator torque cues with rolling pipe-transit averages so white-water dosing adapts smoothly to pulp swings.",
            "backfire": "Shorten dilution actuator stroke times and tighten consistency deadbands under steeper gain so lagging meter shifts trigger swift full valve reversals.",
            "mismatch": "Conduct laboratory burst-strength and tear-resistance tests on finished reel cutouts and bind shift release to physical paper durability beyond fiber meters.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Catalytic Reformer Reactor Heater Coil",
        "sentences": [
            "Petrochemical catalytic reformers turn naphtha into high-octane blendstock in fired furnace coils held at crisp five-hundred-degree exits.",
            "An automated lab octane analyzer drew samples through a long heated loop returning prints nearly an hour late as crews stepped fuel sharply.",
            "Tardy low-octane prints push furnace burners hot enough to crack liquid into waste gas, prompting steep burner cuts an hour later that drop octane flat.",
            "Carbon-coking furnace peaks alternate against off-spec low-octane product tanks across consecutive reformer shifts.",
        ],
        "generic_stall": "Catalytic reformer octane consistency has degraded and fired-heater coil temperatures are cycling past operating envelopes.",
        "remedies": {
            "stabilize": "Widen thermal averaging across two-hour coil trends and trim hourly fuel-gas steps anchored to inlet naphtha composition probes.",
            "backfire": "Expand furnace burner adjustment bands and mandate bold fuel-gas steps under zero smoothing when lagging octane printouts stray off target.",
            "mismatch": "Test product reformate through gas-chromatographic benzene and aromatic assays and bind batch clearance to verified multi-analyte refinery laboratory specifications.",
        },
    },
    # =========================================================================
    # A4_Proxy_Metric_Gaming (8 cases)
    # =========================================================================
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Municipal Drinking-Water Turbidity Monitoring",
        "sentences": [
            "Municipal water plants protect public drinking supplies through balanced flocculation, granular sand filtration, and careful disinfection chemistry.",
            "State compliance reviews tied plant certification scores heavily to ultra-low laser turbidity readings printed off the sand-filter outlet pipe.",
            "Plant chemists overdose aluminum sulfate coagulant and heavy chlorine ahead of sand beds to polish laser clarity readings to record lows.",
            "Filter laser meters print crystal clear; dissolved residual aluminum and toxic trihalomethanes surge past health limits in neighborhood taps.",
        ],
        "generic_stall": "Municipal treated-water chemistry has raised public-health alarms despite spotless optical readings across sand-filter manifolds.",
        "remedies": {
            "stabilize": "Open unannounced residential tap sampling for dissolved aluminum and disinfection byproducts and expand plant compliance audits to check multi-analyte potability assays.",
            "backfire": "Tighten filter-outlet laser turbidity ceilings in half and dock plant certification grades for municipal water treatment shifts posting slightly higher optical haze.",
            "mismatch": "Assign metered daily raw-water pumping allotments to individual regional water treatment plants with tiered pumping tariffs during dry reservoir drawdowns.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Pharmaceutical Tablet Weight Uniformity Check",
        "sentences": [
            "High-speed rotary tablet presses manufacture clinical doses accurately by blending active pharmaceutical powder evenly with binder granules before compression.",
            "Plant quality gates tied line-release grades heavily to narrow automated checkweigher mass prints coming off the press chute.",
            "Line crews top off segregating feed hoppers with dense inert lactose filler once average tablet weights drift slightly light.",
            "Checkweigher strips sit centered in tight milligram bands; blind potency assays uncover weak tablets missing clinical drug strength.",
        ],
        "generic_stall": "Finished pharmaceutical tablet batches have triggered stability recalls even though press-chute weight checks stayed within tolerances.",
        "remedies": {
            "stabilize": "Pull blind stratified blister-pack tablets for independent chromatographic potency and dissolution exams and base line release on full pharmacopeial compliance.",
            "backfire": "Enforce narrower inline checkweigher mass tolerances and penalize tablet press line-release grades for hourly tablet weights straying off nominal milligram center.",
            "mismatch": "Allocate metered clean-room granulation mixer hours to individual tablet product lines with tiered internal booking charges for unbudgeted blender runs.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Refinery Crude Desalter Conductivity Reading",
        "sentences": [
            "Electrostatic crude desalters remove corrosive salts and iron-sulfide mud ahead of atmospheric distillation preheat furnaces.",
            "Refinery scorecards graded unit shifts heavily off low inline brine-conductivity charts printed down the desalter outlet line.",
            "Control teams flood mixing valves with extra wash water to dilute outlet salt ions, forming stable oil-water emulsions that carry heavy dark sludge downstream.",
            "Inline conductivity charts show impressively low salt, yet iron-sulfide deposits plug preheat exchanger tubes in six weeks.",
        ],
        "generic_stall": "Preheat exchanger fouling has accelerated sharply downstream of electrostatic desalters despite nominal brine readings.",
        "remedies": {
            "stabilize": "Test desalted crude in the laboratory for filterable sediment and emulsion moisture and base unit scorecards on downstream exchanger fouling audits.",
            "backfire": "Cut maximum desalter outlet conductivity ceilings and penalize control-room scorecards for automated salt-meter traces nudging upward during crude runs.",
            "mismatch": "Partition refinery wash-water and demulsifier supply headers into metered per-unit quotas with calibrated flow orifices installed across every crude train.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Dairy Pasteurizer Inline Temperature Chart",
        "sentences": [
            "Plate milk pasteurizers kill pathogens cleanly while guarding fresh flavor and native whey proteins in tight thermal residence times.",
            "Plant inspection grades depended heavily on continuous paper chart traces showing wide margin above seventy-two degrees past the holding tube.",
            "Line leads dial heating-water loops ten degrees hotter to avoid low-temperature recorder dips across brief boiler swings.",
            "Holding-tube recorder charts clear every inspection cleanly; scorched whey coats stainless plates and leaves cartoned milk tasting burnt.",
        ],
        "generic_stall": "Packaged dairy shelf life and sensory quality have declined noticeably even though pasteurizer safety charts show clean runs.",
        "remedies": {
            "stabilize": "Pair blind sensory tasting panels with whey-protein denaturation and microbial shelf-life exams to grade milk lines beyond thermometer charts.",
            "backfire": "Lift minimum holding-tube temperature floors higher and levy automatic shift penalties for chart-recorder traces dipping near baseline safety margins.",
            "mismatch": "Assign metered culinary-steam allocations to individual dairy processing lines with calibrated flow orifices installed across every boiler branch header.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Polymer Pellet Melt-Flow Index Spec",
        "sentences": [
            "Polypropylene compounding plants deliver impact-resistant bumper resin with careful reactor chain-length control and thermal stabilizer blending.",
            "Supplier qualification scorecards graded compounding lots heavily off matching an inline capillary rheometer melt-flow viscosity specification.",
            "Compounders inject liquid organic peroxide into heavy off-grade lots to snap long polymer chains swiftly and hit target viscosity prints.",
            "Melt-flow certificates show tight batch uniformity; molded automotive bumpers nonetheless shatter on cold drop-impact benches.",
        ],
        "generic_stall": "Molded polypropylene parts are failing customer impact durability tests despite spotless factory melt-flow certification sheets.",
        "remedies": {
            "stabilize": "Verify compounded resin batches on notched cold-impact benches with molecular-weight chromatography and base lot clearance on mechanical durability qualification.",
            "backfire": "Tighten permissible melt-flow dispersion bands and reject compounding lot certifications for inline rheometer readings drifting outside narrow viscosity limits.",
            "mismatch": "Partition plant pellet-drying nitrogen manifolds into metered per-extruder resin accounts with tiered internal surcharges billed for unscheduled supplemental line purges.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Flue-Gas Stack Opacity Sensor Compliance",
        "sentences": [
            "Industrial coal boiler houses capture fly ash and sulfur gas using maintained electrostatic precipitators and wet limestone scrubbers.",
            "Environmental permit audits targeted optical smoke-opacity light beams across the upper chimney stack while omitting continuous mass-flow gas monitors.",
            "Boiler crews crack secondary dilution-air dampers wide in breeching ducts to scatter soot particles and thin visual plume shade.",
            "Chimney opacity meters display clean compliance; total sulfur-dioxide tonnage and wasted stack heat surge across the valley.",
        ],
        "generic_stall": "Downwind regional air-quality stations are logging elevated sulfur deposition despite clean optical chimney opacity logs.",
        "remedies": {
            "stabilize": "Mount continuous mass-flow sulfur analyzers and oxygen-corrected particulate samplers in the duct and anchor permit audits to total mass emissions.",
            "backfire": "Cut allowable optical chimney opacity limits in half and enforce automatic daily permit fines for light-beam attenuation edging slightly upward.",
            "mismatch": "Assign metered limestone slurry allotments and dedicated scrubber header capacity per coal boiler with flow orifices restricting uneven header draws.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Wastewater Effluent Clarity Compliance Check",
        "sentences": [
            "Organic chemical complexes treat wash wastewater in biological aeration lagoons breaking down dissolved solvents and biological sludge.",
            "Municipal sewer permits scored plant outfalls primarily off visual clarity tubes and filtered solid-particle weights checked daily.",
            "Treatment crews dump heavy cationic polymer flocculants into clarifiers to drop cloudy particles fast while neglecting lagoon aeration blowers.",
            "Outfall discharge runs visibly transparent; heavy dissolved acetone and phenolic solvents flow untreated toward river intakes.",
        ],
        "generic_stall": "Receiving river ecology shows chemical stress downstream of plant outfalls even though visual effluent clarity reports stay clean.",
        "remedies": {
            "stabilize": "Open routine laboratory chemical-oxygen-demand, solvent gas-chromatography, and aquatic toxicity testing on composite outfall samples beyond simple visual clarity tubes.",
            "backfire": "Tighten suspended-particle discharge ceilings narrower and penalize wastewater teams for visual outfall clarity slipping slightly below clear glass benchmarks.",
            "mismatch": "Allocate metered daily chemical-oxygen-demand discharge quotas to individual chemical synthesis wings with tiered internal treatment tariffs billed for high-strength dumps.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Steel Heat-Treatment Surface Hardness Test",
        "sentences": [
            "Metallurgical heat-treatment shops build tough industrial transmission gears through deep carburizing soaks plus controlled oil quenching and tempering.",
            "Quality gates certified finished gear lots off quick Rockwell diamond-cone indentation measurements pressed into outer tooth skins.",
            "Furnace crews shorten soaking hours and lift rapid induction skin heating to harden outer millimeters swiftly and trim kiln fuel bills.",
            "Finished gears pass surface Rockwell hardness tests cleanly; shallow uncarburized tooth cores snap violently under field torque.",
        ],
        "generic_stall": "Industrial transmission gears are experiencing premature field tooth fractures despite clean factory surface-hardness certificates.",
        "remedies": {
            "stabilize": "Run destructive cross-section microhardness traverses and core metallographic grain exams on random lot samples beyond outer tooth skin checks.",
            "backfire": "Lift minimum Rockwell surface-hardness release floors and reject shift batches for outer tooth indentations falling even one point shy.",
            "mismatch": "Partition endothermic furnace atmosphere gas mains into metered per-kiln quotas with calibrated steel flow orifices curbing uneven header draws.",
        },
    },
    # =========================================================================
    # A5_Commons_Depletion (8 cases)
    # =========================================================================
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Plant-Wide High-Pressure Steam Header",
        "sentences": [
            "Coal-fired utility boilers distribute thirty-bar saturated steam along a ring pipe feeding eight chemical reactor wings.",
            "Site accounting removed building steam metering, allowing unit crews to crack jacket valves open during winter warmups unbilled.",
            "Building leads across six production areas open bypass traps together on cold mornings to heat kettles fast while neighboring wings drag pressure down.",
            "Ring-pipe pressure sags under twenty bar across the complex, stalling distillation reboilers and halting solvent stripping in every building.",
        ],
        "generic_stall": "Site high-pressure steam manifold stability has eroded and reactor heating operations across multiple buildings face frequent interruptions.",
        "remedies": {
            "stabilize": "Install metered flow orifices on individual reactor branch lines and boost tiered steam surcharges to buildings drawing past allocated thermal quota.",
            "backfire": "Fire a supplemental standby boiler directly into the thirty-bar ring pipe so chemical reactor buildings pull larger winter steam volumes freely.",
            "mismatch": "Measure boiler-drum alkaline reserve levels with inline titrators and expand continuous chemical replenishment past chronic acidic seawater condenser tube corrosion.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Shared Cooling-Tower Cold-Basin Return",
        "sentences": [
            "Forced-draft cooling towers circulate chilled twenty-four-degree water out of a concrete sump across twelve petrochemical overhead condensers.",
            "Plant policy left condenser outlet valves unthrottled and stripped per-train thermal budgets during humid July afternoons.",
            "Unit crews crack return valves wide across distillation bays to seize maximum cold flow while adjacent towers return hot water to the sump.",
            "Sump supply water warms eight degrees past specification, breaking vacuum across overhead condensers plant-wide.",
        ],
        "generic_stall": "Central cooling-tower thermal margins have deteriorated and overhead condensers across the petrochemical complex are losing vacuum.",
        "remedies": {
            "stabilize": "Divide chilled-water circulation into separate per-train allotments fitted with balancing orifices and assess thermal-load fees on hot unit returns.",
            "backfire": "Install an auxiliary circulation impeller onto the cold-basin header so pumps move larger unthrottled water volumes through all twelve unit branches.",
            "mismatch": "Track hidden cooling-loop corrosion inhibitor levels every shift and boost continuous chemical dosing past chronic city makeup water dilution.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Central Nitrogen Purge Distribution Main",
        "sentences": [
            "A liquid-nitrogen vaporizer bank supplies oxygen-free blanketing pressure to forty flammable solvent storage vessels across the tank farm.",
            "Maintenance guidelines removed purge flow meters so turnaround crews could run unmonitored gas sweeps through washed drums.",
            "Contract mechanics leave two-inch nitrogen hoses roaring overnight across multiple tank dikes to dry cleaned sumps ahead of inspection shifts.",
            "Header blanketing pressure drops near atmospheric across the yard, sounding oxygen-ingress sirens on active hydrocarbon vessels.",
        ],
        "generic_stall": "Tank-farm inert blanketing reliability has weakened and vaporizer distribution headers are struggling to hold safe operating pressures.",
        "remedies": {
            "stabilize": "Fit calibrated mass-flow restrictors across dike branches and assign separate monthly nitrogen budgets backed by tiered maintenance billing so pressure holds.",
            "backfire": "Connect a portable liquid-nitrogen vaporizer onto the open plant header so turnaround teams pull larger unthrottled purge flows during drum sweeps.",
            "mismatch": "Monitor activated-carbon vent bed saturation through mid-bed probes and schedule media changeouts ahead of chronic solvent vapor breakthrough across tanks.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Shared Solvent Recovery Distillation Tank",
        "sentences": [
            "Fine-chemical synthesis bays pipe spent toluene and acetone washings into a batch recovery still for economical solvent purification.",
            "Plant accounting stopped measuring incoming stream purity per bay, accepting mixed washings into the slop feed drum without surcharge.",
            "Synthesis teams quit segregating water rinses and dark tars locally, dumping contaminated wash batches straight down the slop pipe.",
            "Emulsified slops blind recovery still trays continuously, cutting purified solvent return below half requirement for every reactor bay.",
        ],
        "generic_stall": "Central solvent recovery yields have fallen steeply and synthesis bays face recurring shortages of purified recycle solvents.",
        "remedies": {
            "stabilize": "Assign weekly recovery-still feed quotas per synthesis building and bill escalating disposal tariffs on unsegregated wet solvent batches.",
            "backfire": "Bolt a larger slop holding drum onto the recovery still feed line so synthesis bays discharge greater mixed washings.",
            "mismatch": "Test recovery-still caustic neutralizing reserves each shift and step up continuous alkaline dosing past incoming acidic hydrolysis impurities.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Multi-Reactor Catalyst Regeneration Kiln",
        "sentences": [
            "Refinery hydrotreating complexes burn carbon coke off spent cobalt-molybdenum pellets inside a continuous rotary regeneration kiln.",
            "Plant dispatch let hydrotreater leads schedule kiln burn-off slots unpriced carrying no annual tonnage ceilings.",
            "Unit chiefs ship mildly deactivated catalyst beds to the kiln early to grab marginal octane gains while adjacent hydrotreaters wait for openings.",
            "Kiln drum capacity saturates completely, leaving heavily coked high-pressure units parked idle weeks past planned turnarounds.",
        ],
        "generic_stall": "Catalyst regeneration kiln schedules have congested severely and hydrotreating trains are losing production days awaiting fresh catalyst.",
        "remedies": {
            "stabilize": "Partition annual rotary-kiln tonnage into separate per-unit allocations and levy surcharge fees on unscheduled early catalyst dumps so critical beds clear.",
            "backfire": "Boost kiln drum firing heat and open weekend shifts in the rotary furnace roster so hydrotreater chiefs book wider burn-off tonnage.",
            "mismatch": "Measure active hydrotreater catalyst surface area through weekly lab micro-reactors and upgrade feed desulfurization ahead of chronic sulfur catalyst poisoning.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Central Instrument-Air Compressor Receiver",
        "sentences": [
            "Dry, oil-free instrument-air compressors feed pneumatic control valve positioners across the chemical site out of a tall receiver drum.",
            "Field mechanics plumbed quick-coupler hoses onto the clean air pipe for pneumatic impact tools and dust blasting unbilled.",
            "Maintenance teams tap high-pressure dry instrument air simultaneously across three operating wings during routine afternoon cleanups.",
            "Receiver pressure bleeds below four bar across the plant, letting pneumatic reactor control valves drift shut unpredictably.",
        ],
        "generic_stall": "Plant pneumatic valve stability has deteriorated sharply and central dry instrument-air receivers are failing to hold nominal pressure.",
        "remedies": {
            "stabilize": "Move pneumatic tool drops onto separate metered utility compressors and fit flow orifices across unit instrument-air distribution branches.",
            "backfire": "Start an auxiliary standby air compressor feeding directly into the receiver drum to satisfy expanding maintenance tool demand.",
            "mismatch": "Measure desiccant dryer bed moisture saturation through internal dewpoint meters and boost purge regeneration rates past wet-air ingress.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Shared Chilled-Glycol Jacket Manifold",
        "sentences": [
            "Commercial brewery cellars hold exact fermentation temperatures across twenty-four conical tanks piped to a minus-four-degree propylene-glycol header.",
            "Cellar instructions left manual jacket bypass valves unrestricted so shift brewers could crash-cool finished lagers at peak pump draw.",
            "Brewers crack full bypass valves across six freshly pitched and crashing tanks simultaneously to beat bottling targets while neighboring cellars warm.",
            "Header glycol supply climbs past two degrees, breeding sharp off-flavor esters across active fermenters and stalling yeast settling.",
        ],
        "generic_stall": "Cellar glycol cooling temperatures have drifted upward and fermentation consistency across active brewery tanks is deteriorating.",
        "remedies": {
            "stabilize": "Assign separate glycol thermal quotas per cellar bay and fit calibrated balancing orifices curbing peak crash-cool draws so fermenter temperatures hold.",
            "backfire": "Bolt a supplemental glycol circulation pump onto the open cellar header so pumps move larger cold-fluid flows through every tank jacket.",
            "mismatch": "Test glycol corrosion-inhibitor reserves through monthly lab titrations and lift chemical replenishment rates steadily past chronic cellar makeup fluid losses.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Common Plant Effluent Equalization Basin",
        "sentences": [
            "Textile dyeing plants temper hot caustic scourings inside an aerated equalization lagoon feeding biological clarifiers.",
            "Site discharge protocols omitted per-hall effluent quotas, letting twelve dye-houses flush hot spent vats down the trench upon batch completion.",
            "Shift leads across competing fabric lines open vat drain valves together near shift change to clear kettles fast ahead of night crews.",
            "Severe thermal and caustic shock overwhelms the equalization basin, killing aerobic clarifier bacteria and tripping permit alarms.",
        ],
        "generic_stall": "Biological wastewater clarifier activity has faltered sharply and textile complex effluent quality is drifting out of permit range.",
        "remedies": {
            "stabilize": "Enforce hourly caustic discharge quotas per dye hall using flow-restricting weir gates and tiered treatment tariffs on peak vat dumps.",
            "backfire": "Excavate a supplemental holding pit tied into the open equalization trench so dye halls drain hot spent vats rapidly.",
            "mismatch": "Monitor aerobic basin dissolved-alkalinity reserves with continuous titrators and boost steady lime dosing past chronic organic-acid fermentation loads.",
        },
    },
    # =========================================================================
    # A6_Buffer_Cliff_Collapse (8 cases)
    # =========================================================================
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Boiler Feedwater Alkaline Reserve Exhaustion",
        "sentences": [
            "Industrial steam drums carry dissolved trisodium phosphate reserves neutralizing trace mineral acids leaking out of turbine condensers.",
            "A hairline seawater weep opened inside a condenser tube bundle as plant chemists cut quarterly phosphate titrations to trim lab spending.",
            "Dissolved phosphate absorbed entering mineral acid over four seasons; boiler-drum acidity meters remained pinned at ten-point-five.",
            "Once phosphate runs out, drum acidity drops steeply within hours, riddling superheater alloy tubes with harsh corrosive pitting.",
        ],
        "generic_stall": "Industrial steam-drum water chemistry has suffered sudden severe instability and high-pressure boiler tubes face acute corrosion risk.",
        "remedies": {
            "stabilize": "Install continuous inline phosphate-reserve titrators on drum blowdowns and plug weeping condenser tubes while raising alkaline dosing past salt ingress.",
            "backfire": "Skip routine boiler-water phosphate titrations and follow calm drum acidity charts so water-treatment budgets stay lean through summer runs.",
            "mismatch": "Sequence boiler feedwater valve clearance ahead of burner ignition and enforce timed override relays releasing stalled manifold interlocks during plant startup.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Molecular-Sieve Natural Gas Dehydrator Bed",
        "sentences": [
            "Cryogenic gas liquefaction plants strip entrained water vapor inside tall vessels loaded with porous zeolite molecular-sieve beads.",
            "Mist carryover off a worn separator doubled inlet moisture loading while shift crews kept thermal regeneration schedules unchanged.",
            "Fresh lower zeolite layers captured the advancing wet zone across ten normal days; outlet dewpoint gauges sat flat at minus seventy degrees.",
            "Moisture slips past the bottom zeolite layer abruptly, pouring wet natural gas into cryogenic exchangers and freezing aluminum passages solid.",
        ],
        "generic_stall": "Cryogenic gas dehydration performance has encountered sudden severe moisture breakthrough and liquefaction cold-box operations have tripped offline.",
        "remedies": {
            "stabilize": "Mount mid-bed moisture probes in the zeolite vessel and overhaul the worn mist separator while shortening thermal regeneration intervals.",
            "backfire": "Silence intermediate tower temperature alerts and point to dry outlet dewpoint charts for extended multi-day dehydration run lengths.",
            "mismatch": "Sequence adsorber repressurization valves in fixed order with timed automatic safety vents clearing jammed dual-bed check valves during cycling.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Sacrificial Zinc Anode Marine Condenser",
        "sentences": [
            "Coastal power condensers bolt heavy sacrificial zinc blocks inside seawater waterboxes to shield iron shells against galvanic corrosion.",
            "Warmer high-salinity bay water sped galvanic metal consumption as maintenance schedules pushed dry waterbox anode inspections back two outages.",
            "Dissolving zinc blocks protected iron plates across three years; shell ultrasonic thickness checks and heat duty held nominal.",
            "Vanishing zinc stubs uncover iron tube sheets suddenly, sparking rapid galvanic perforation and saltwater leaks inside boiler condensate.",
        ],
        "generic_stall": "Coastal seawater condenser integrity has deteriorated abruptly and saltwater intrusion is threatening steam-turbine condensate purity.",
        "remedies": {
            "stabilize": "Install permanent reference-electrode potential meters in seawater boxes and replace worn zinc blocks every outage while boosting cathodic protection current.",
            "backfire": "Move dry waterbox inspection intervals eighteen months outward and cite clean cooling-duty charts so scheduled marine condenser outages stay deferred.",
            "mismatch": "Sequence seawater waterbox purge valves in numbered order with timed vent override switches releasing mutually jammed dual marine condenser loops.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Lubricating Oil Antioxidant Additive Depletion",
        "sentences": [
            "Centrifugal process-gas compressors circulate synthetic turbine oil fortified with phenolic stabilizers quenching hot oxidation radicals.",
            "Warmer bearing return oil sped chemical oxidation as reliability crews tracked quarterly viscosity logs to decide sump oil drains.",
            "Phenolic stabilizers intercepted thermal radicals across sixty uneventful weeks; sump viscosity, vibration traces, and filter pressure held flat.",
            "Vanishing antioxidant chemistry turns bulk sump oil into dark acid varnish inside seventy-two hours, seizing main rotor bearings.",
        ],
        "generic_stall": "Process compressor lubrication stability has degraded abruptly and main journal bearings are experiencing rapid thermal fouling.",
        "remedies": {
            "stabilize": "Measure residual phenolic stabilizer levels using voltammetric lab assays and flush fouled lube coolers while scheduling oil top-ups past oxidation burn.",
            "backfire": "Cancel specialized additive voltammetry tests and point to flat viscosity logs to stretch compressor sump oil drains another fiscal year.",
            "mismatch": "Sequence seal-gas valve clearance ahead of compressor rotor start with automatic timed interlock switches releasing held compressor startup permissives.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Activated-Carbon Vapor Recovery Canister",
        "sentences": [
            "Aromatic chemical loading racks sweep displaced benzene tank vapors through tall beds of granular activated carbon ahead of atmospheric vents.",
            "Worn railcar dome gaskets doubled vapor loading entering the primary vessel as operators watched an outlet chimney flame-ionization detector.",
            "Upper carbon granules captured the extra benzene vapor across six quiet weeks; stack emission displays held flat at zero.",
            "Saturation crosses the outlet layer suddenly, discharging concentrated benzene plumes straight up the chimney and sounding perimeter alarms.",
        ],
        "generic_stall": "Vapor recovery stack emissions have jumped unexpectedly and railcar loading operations face immediate environmental shutdown.",
        "remedies": {
            "stabilize": "Mount mid-bed hydrocarbon sensors along the carbon vessel and replace worn railcar dome gaskets while shortening steam regeneration intervals.",
            "backfire": "Mute mid-bed hydrocarbon warnings and cite zero-reading outlet stack gauges to keep carbon canisters online through summer shipping.",
            "mismatch": "Sequence railcar vapor-header vent valves in numbered order with timed interlock bypass switches clearing mutually held vapor transfer manifolds.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Refractory Brick Kiln Insulation Wear",
        "sentences": [
            "Copper smelting flash furnaces protect outer water-cooled jackets behind thick alumina refractory bricks resisting molten slag abrasion.",
            "Acidic iron-silica slag accelerated brick spalling inside the hearth as furnace leads watched outer jacket infrared cameras across continuous runs.",
            "Twelve inches of dense refractory shielded outer metal over forty-eight productive weeks; exterior infrared scans stayed cool and copper output brisk.",
            "Spalling wears through the last brick course abruptly, exposing molten matte to exposed metal and melting a glowing blowout hole across the hearth.",
        ],
        "generic_stall": "Flash smelting furnace wall integrity has failed suddenly and molten slag containment is facing urgent operational peril.",
        "remedies": {
            "stabilize": "Embed multi-depth wear thermocouples in refractory brick courses and rebalance furnace flux chemistry while scheduling hot gunning patches.",
            "backfire": "Skip embedded wear-sensor repairs during turnarounds and reference cool exterior infrared scans so continuous furnace smelting campaigns stretch longer.",
            "mismatch": "Sequence burner ignition ahead of matte-tapping interlocks with timed override relays releasing mutually held copper smelter hearth discharge gates.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Cooling-Loop Corrosion Inhibitor Film Drain",
        "sentences": [
            "Closed pharmaceutical chiller circuits carry molybdate passivating salts forming microscopic protective oxide coatings across pipe walls.",
            "Unlogged pump-seal drips triggered weekly fresh city-water top-ups as facility engineers watched chilled-water supply thermometers.",
            "Residual molybdate coatings checked pipe rust across thirty-eight normal weeks; loop water ran clear and chiller heat transfer looked crisp.",
            "Vanishing passive film triggers rapid iron-oxide scale formation inside days, choking narrow plate-exchanger passages across clean-room air handlers.",
        ],
        "generic_stall": "Closed chilled-water loops are experiencing sudden severe iron-oxide fouling and clean-room thermal control has deteriorated rapidly.",
        "remedies": {
            "stabilize": "Test dissolved molybdate inhibitor concentration weekly and rebuild weeping mechanical pump seals while boosting automated chemical dosing tied directly to makeup meters.",
            "backfire": "Trim laboratory inhibitor concentration assays and trust crisp chilled-water supply-temperature traces to defer scheduled overhauls on minor chiller mechanical seal leaks.",
            "mismatch": "Sequence chiller-header valve openings in strict numerical order with timed interlock overrides venting mutually blocked parallel hydraulic cooling water circuits.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Anaerobic Digester Bicarbonate Alkalinity Loss",
        "sentences": [
            "Biogas waste digesters carry dissolved sodium bicarbonate alkalinity neutralizing organic fatty acids generated during anaerobic breakdown.",
            "High-sugar cannery effluent boosted acid-forming bacteria steeply as operators tracked daily methane burner meters and neutral digester acidity.",
            "Dissolved bicarbonate absorbed climbing volatile acids across three productive weeks; methane flames burned bright and pH gauges held neutral.",
            "Once bicarbonate runs dry, tank acidity plunges below six within hours, wiping out sensitive methanogen microbes and halting biogas output for seasons.",
        ],
        "generic_stall": "Anaerobic biogas reactor performance has collapsed abruptly and methane generation has dropped to near zero across tanks.",
        "remedies": {
            "stabilize": "Titrate volatile-acid to bicarbonate ratios twice daily and trim high-sugar cannery surges while boosting continuous sodium bicarbonate feed.",
            "backfire": "Discontinue daily alkalinity titrations and point to bright methane burner output and neutral acidity traces for admitting heavier cannery waste.",
            "mismatch": "Sequence primary digester outlet openings ahead of transfer pumps with timed release switches clearing mutually held biogas sludge mixing loops.",
        },
    },
    # =========================================================================
    # A7_Circular_Deadlock (8 cases)
    # =========================================================================
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Heat-Integrated Distillation Column Network",
        "sentences": [
            "Heat-integrated petrochemical towers couple separation duties thermally so overhead vapor leaving Tower Beta boils Tower Alpha while Alpha bottoms preheat Beta.",
            "Safety interlock programming kept automated crude valves closed when downstream thermal switches read cold.",
            "Tower Alpha checks for hot overhead vapor off Tower Beta while Tower Beta checks for warm bottoms off Tower Alpha.",
            "Neither coupled distillation tower produces a drop of distillate over thirty-six idle hours following scheduled plant turnarounds.",
        ],
        "generic_stall": "Heat-integrated distillation towers cannot establish steady separation flow and refinery turnaround restart schedules have stalled completely.",
        "remedies": {
            "stabilize": "Fire auxiliary trim steam on Tower Alpha ahead of Tower Beta startup and shorten interlock bypass timers so distillation separation begins.",
            "backfire": "Set six-hour thermal-soak dwell timers and mount duplicate vessel temperature transmitters so paired distillation towers confirm matched operating warmth longer.",
            "mismatch": "Install automated train isolation trips and flare excess tower vapor on site so one upset column spares parallel refinery distillation towers.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Closed-Loop Solvent Extraction & Stripping Pair",
        "sentences": [
            "Copper hydrometallurgy circuits circulate organic solvent continuously across a primary mixer-settler extractor and an acid stripping vessel.",
            "Updated spill-prevention logic held outlet transfer motors off if receiving vessel levels drifted outside tight mid-band targets.",
            "Primary Extractor waits for lean solvent return off Stripper Vessel while Stripper Vessel waits for loaded extract off Primary Extractor.",
            "Copper recovery halts across the extraction hall as transfer motors hum idly against shut discharge valves.",
        ],
        "generic_stall": "Solvent extraction and stripping vessels have stalled at near-zero circulation and metal recovery operations are halted.",
        "remedies": {
            "stabilize": "Start Primary Extractor onto a local recycle line ahead of Stripper Vessel and shorten Stripper interlock release timers to ten minutes.",
            "backfire": "Set forty-minute tank settling holds and mount redundant ultrasonic level probes so paired vessels confirm balanced fluid levels longer.",
            "mismatch": "Enforce flow transfer ceilings across parallel mixer-settler banks and divert upset leach streams locally into emergency holding ponds.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Tri-Vessel Synthesis Startup Interlock",
        "sentences": [
            "Emissions-free specialty skids link Synthesis Vessel Alpha, Caustic Drum Beta, and Vent Scrubber Gamma inside a closed circuit.",
            "Safety wiring inserted hard permissive checks across three vessels demanding confirmed circulation from the upstream neighbor during startup.",
            "Vessel Alpha checks vent suction off Scrubber Gamma, Scrubber Gamma checks caustic flow off Drum Beta, and Drum Beta checks discharge off Vessel Alpha.",
            "All three interconnected skids remain idle producing zero chemical output as control screens flash endless permissive-hold alerts.",
        ],
        "generic_stall": "Continuous specialty synthesis skids remain frozen in startup hold mode and scheduled batch deliveries have ceased entirely.",
        "remedies": {
            "stabilize": "Energize Caustic Drum Beta on internal recycle under a numbered startup sequence and shorten permissive release timers so Vessel Alpha unlocks.",
            "backfire": "Program two-hour permissive check delays and install inline flow switches across all three coupled specialty synthesis vessels during plant startup.",
            "mismatch": "Install individual train isolation trips and dedicated local scrubbers on each synthesis skid so thermal upsets stay confined within one line.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Dual-Chamber Pressure-Swing Adsorber Lock",
        "sentences": [
            "Hydrogen purification skids alternate twin pressurized adsorbent beds across high-pressure product delivery and low-pressure impurity blowdown.",
            "Controller firmware tightened cross-bed pressure-equalization checks so neither vessel opens an inlet port ahead of partner seal verification.",
            "Bed North seeks equalization gas off Bed South while Bed South verifies the outlet manifold seal on Bed North.",
            "Pure hydrogen delivery ceases across the hydrocracker header while pressurized adsorbent beds stand motionless.",
        ],
        "generic_stall": "Hydrogen pressure-swing purification skids have halted product delivery and downstream hydrotreating units lack clean gas supply.",
        "remedies": {
            "stabilize": "Designate Bed North master equalization priority in a fixed switching hierarchy with thirty-second vent timers overriding held partner valves.",
            "backfire": "Program five-minute equalization dwell pauses and bolt bigger surge manifolds so twin beds settle longer ahead of valve cycling.",
            "mismatch": "Install manifold flow ceilings across each purification skid and vent excess raw synthesis gas on site to spare parallel adsorber units.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Steam-Turbine & Boiler Feed Pump Loop",
        "sentences": [
            "Cogeneration powerhouses spin primary high-pressure boiler feedwater pumps using extraction steam tapped off the main boiler header.",
            "Boiler safety revisions cut gas burners on low drum water while keeping the feedwater drive purely steam-powered.",
            "The steam-driven feed turbine needs header pressure off the boiler to spin; boiler ignition switches need pumped drum water to light.",
            "Following a trip, the powerhouse stands cold and unpressurized as turbine and burner stall each other.",
        ],
        "generic_stall": "Industrial cogeneration restart operations have locked up completely and plant steam headers remain depressurized.",
        "remedies": {
            "stabilize": "Install an electric-motor jockey pump to fill boiler drums ahead of lighting and shorten ignition interlock release timers so steam builds.",
            "backfire": "Lengthen low-water burner delay timers and install a larger steam accumulator drum so the turbine pump holds longer for header pressure.",
            "mismatch": "Install automated check-valve isolation on individual powerhouse boilers and cut non-critical process steam headers on site during single-boiler nozzle flameouts.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Cryogenic Air-Separation Cold-Box Interlock",
        "sentences": [
            "Cryogenic air-separation cold boxes link a high-pressure nitrogen tower thermally to a low-pressure oxygen condenser inside an insulated shell.",
            "Restart automation kept tower valves closed whenever paired exchanger sumps read low liquid inventory.",
            "High-pressure air valves check for liquid nitrogen reflux off the condenser; the condenser needs warm high-pressure sump boil-up vapor.",
            "Liquid oxygen and nitrogen shipments halt across the industrial gas plant over forty-eight unproductive hours.",
        ],
        "generic_stall": "Cryogenic air-separation columns have stalled during restart and industrial oxygen supply pipelines sit empty.",
        "remedies": {
            "stabilize": "Prime the low-pressure cold-box sump from liquid storage ahead of air flow and enforce timed valve overrides unlocking high-pressure feed.",
            "backfire": "Hold four-hour cooldown equilibration pauses and wire extra differential pressure gauges to allow longer natural inter-column thermal balance.",
            "mismatch": "Install train isolation trip valves and vent excess compressed feed air on site so one tripped cold box spares parallel plants.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Chlor-Alkali Brine & Caustic Heat Loop",
        "sentences": [
            "Membrane chlor-alkali halls preheat saturated salt brine using waste heat recovered off hot depleted anolyte leaving electrolyzer banks.",
            "Cell-protection logic stopped rectifier energization below sixty-five-degree brine inlet temperature while holding brine motors idle on cold anolyte.",
            "The brine saturator needs warm anolyte return off active cells; electrolyzer rectifiers check for heated saturated brine at inlets.",
            "Chlorine and caustic soda generation hangs idle following every grid substation interruption.",
        ],
        "generic_stall": "Electrolyzer hall startup sequences have stalled indefinitely and chlorine production cells cannot be energized.",
        "remedies": {
            "stabilize": "Heat saturated brine externally with trim steam under a staged startup sequence and add timed permissive overrides so electrolyzers energize cleanly.",
            "backfire": "Set two-hour warmup hold timers and install larger brine holding tanks so shift operators allow longer natural loop warming.",
            "mismatch": "Enforce rectifier current transfer ceilings across parallel electrolyzer halls and isolate individual membrane stacks on site during busbar thermal faults.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Polymer Monomer-Recycle & Condenser Lock",
        "sentences": [
            "Continuous emulsion latex reactors liquefy unreacted overhead vinyl monomer using chilled returning emulsion piped across an external exchanger.",
            "Revised interlock code held monomer charge valves shut on low day-tank level while holding emulsion circulation idle on cold reactor walls.",
            "The overhead condenser needs chilled emulsion circulation to refill the monomer day tank; charge valves check for refilled day-tank levels.",
            "Continuous latex lines stand motionless as interlocked valves hold shut across the reactor hall.",
        ],
        "generic_stall": "Continuous emulsion latex lines remain locked out of production and reactor feed circulation cannot resume.",
        "remedies": {
            "stabilize": "Supply chilled plant water to the monomer condenser ahead of pumping with fifteen-minute timer overrides releasing stalled vinyl monomer feed interlocks.",
            "backfire": "Program thirty-minute level-verification delays and mount extra day-tank radar probes so paired pumps confirm matched liquid signals longer.",
            "mismatch": "Install automated reactor isolation trips and dump excess vinyl monomer into local quench tanks to protect parallel emulsion latex reactors.",
        },
    },
    # =========================================================================
    # A8_Cascading_Spillover (8 cases)
    # =========================================================================
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Parallel Shell-and-Tube Crude Preheat Trains",
        "sentences": [
            "Shell-and-tube preheat trains warm raw refinery crude oil at eighty-five percent rated hydraulic drop along parallel banks.",
            "Heavy asphaltene fouling shut Train Alpha down, prompting header controllers to divert Alpha oil flow through Train Beta.",
            "Doubled velocity burst Train Beta pressure ceilings rapidly, closing Beta isolation gates and shifting heavy crude surges into Train Gamma and Train Delta.",
            "Preheat trains across the atmospheric unit trip cold in half an hour, causing a site refinery outage.",
        ],
        "generic_stall": "Atmospheric crude preheat trains are tripping offline rapidly and overall refinery feed throughput has collapsed.",
        "remedies": {
            "stabilize": "Tighten flow-transfer ceilings across individual preheat headers and cut raw crude charge rates on site during single exchanger outages.",
            "backfire": "Strip per-train flow-transfer caps and hold header bypass gates open so surviving exchangers absorb entire crude flow from fouled trains.",
            "mismatch": "Open supplemental brine jacket cooling and inject chilled inert quench oil across fouled exchanger shells to arrest rapid exothermic breakdown.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Multi-Boiler Industrial Steam Generation Bank",
        "sentences": [
            "Identical water-tube boilers generate kraft paper-mill process steam at ninety percent firing duty along the powerhouse row.",
            "A plugged oil nozzle extinguished North Boiler, throwing the mill steam deficit onto Central Boiler headers.",
            "Abrupt steam draw pulled Central drum water below safety floors rapidly, shutting Central down and shifting full mill demand onto South Boiler.",
            "Powerhouse boilers extinguish in rapid succession, leaving paper-machine drying cylinders cold across the mill.",
        ],
        "generic_stall": "Powerhouse steam generation has suffered multiple rapid unit trips and mill heating headers have lost pressure completely.",
        "remedies": {
            "stabilize": "Enforce per-boiler steam draw ceilings and cut non-critical digester heating branches on site during any single boiler flameout.",
            "backfire": "Remove inter-boiler draw ceilings and enforce full mill steam absorption by surviving boiler masters following any nozzle flameout.",
            "mismatch": "Inject cold demineralized quench water and cut fuel-nozzle firing sharply to arrest climbing combustion enthalpy inside powerhouse boiler fireboxes.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Parallel Hydrogenation Reactor Bed Array",
        "sentences": [
            "Trickle-bed hydrocrackers process heavy vacuum gas oil at tight catalyst thermal margins along parallel refinery reactors.",
            "A localized hot spot triggered an urgent quench inside Reactor East, prompting manifold logic to send East oil flow into Reactor Center.",
            "Heavy exothermic oil flow pushed Center past thermal cutoffs shortly afterward, diverting swelling feedstock onto Reactor West.",
            "Hydrocracking beds across the unit shut down in quick succession, halting refinery diesel output for four days.",
        ],
        "generic_stall": "Parallel hydrogenation reactor beds are experiencing rapid sequential shutdowns and refinery diesel conversion has halted.",
        "remedies": {
            "stabilize": "Tighten cross-bed feed diversion caps to safe thermal headroom and divert surplus vacuum gas oil into local slop tanks.",
            "backfire": "Widen automated feed-header transfer gates so active hydrocracking beds absorb one hundred percent of oil diverted from quenched reactors.",
            "mismatch": "Flood active trickle beds with cold hydrogen quench gas and dilute heavy aromatic feed concentration to arrest exothermic bed warming.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Multi-Cell Cooling Tower Fan Bank",
        "sentences": [
            "Forced-draft cooling-tower bays reject petrochemical heat at peak motor amperage during humid summer afternoons.",
            "A shattered gearbox shaft stopped Harbor Cell, causing distribution sluices to spread Harbor hot water over Ridge, Summit, and Canyon bays.",
            "Heavy spray surges increased air drag across Ridge fill decks, tripping its fan motor on thermal overload and diverting steeper flow into Summit and Canyon.",
            "Motor overload cutoffs silence cooling tower bays across the utility deck inside one quarter hour.",
        ],
        "generic_stall": "Forced-draft cooling tower fan banks are tripping offline in rapid sequence and utility cooling capacity has vanished.",
        "remedies": {
            "stabilize": "Set per-cell spray-header flow caps and throttle non-critical process heat exchangers on site during any cooling bay outage.",
            "backfire": "Open inter-cell distribution sluices wide so surviving cooling bays take full hot return water from stopped fan decks.",
            "mismatch": "Dilute heated chemical process streams and inject auxiliary chilled brine to arrest climbing exothermic heat release inside chemical reactors.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Parallel Membrane Bioreactor Filtration Skids",
        "sentences": [
            "Hollow-fiber membrane skids filter industrial wastewater sludge continuously at rated permeate flux along parallel bays.",
            "A torn fiber cassette isolated Cedar Skid, forcing manifold valves to divert Cedar raw sludge into Pine Skid.",
            "Sudden flux surge spiked transmembrane vacuum over Pine past fouling limits, diverting swelling raw sludge into Birch and Willow skids.",
            "Membrane filtration skids across the facility halt within an hour, threatening raw effluent spills over the treatment yard.",
        ],
        "generic_stall": "Parallel membrane filtration skids are hitting repeated high-vacuum shutdowns and wastewater treatment throughput has stalled.",
        "remedies": {
            "stabilize": "Cut mixed-liquor transfer rates per membrane skid to safe flux headroom and open local storm holding tanks for surplus influent.",
            "backfire": "Strip per-skid inflow transfer ceilings and program automated manifold valves to send plant wastewater straight into active filtration skids.",
            "mismatch": "Dose chilled neutralizing quench fluid and dilute concentrated chemical reagent inflows to arrest rapid exothermic decomposition in equalization tanks.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Multi-Furnace Ethylene Steam Cracker Row",
        "sentences": [
            "Radiant cracking furnaces convert ethane gas into ethylene at tight tube-skin metallurgical limits along an olefin row.",
            "Heavy coke buildup pulled Furnace Maple into urgent decoking, leading cracked-gas compressors to pull missing ethane into Furnace Oak.",
            "Elevated mass flux pushed Oak radiant coils past metal temperature ceilings in two hours, feeding extra gas into Ash, Elm, and Aspen units.",
            "High-temperature coil trips take cracking furnaces across the olefin row out of service before shift change.",
        ],
        "generic_stall": "Ethylene steam cracking furnaces are tripping on tube-skin temperature alarms and olefin complex output has dropped steeply.",
        "remedies": {
            "stabilize": "Set per-furnace ethane feed ceilings and flare incoming pipeline gas on site during single cracking furnace decoking runs.",
            "backfire": "Lift compressor suction targets so remaining cracking furnaces absorb full missing ethane feed during any single unit decoking.",
            "mismatch": "Inject extra dilution steam and cut firebox burner fuel sharply to arrest rapid coke-forming thermal reactions in cracking coils.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Parallel Batch Vacuum-Dryer Condenser Bank",
        "sentences": [
            "Shell-and-tube condensers liquefy evaporated methanol vapor inside fine-chemical drying halls at high chilled-brine heat duty.",
            "A cracked mechanical seal dropped West Condenser off vacuum, swinging full solvent boil-off into Central Condenser coils.",
            "Excess latent heat overwhelmed Central chilled tubes, pushing vapor pressure past rupture alarms and sending swelling solvent flow into East Condenser.",
            "Overpressure relief trips halt drying hall condensers in sequence and vent solvent vapor straight to thermal oxidizers.",
        ],
        "generic_stall": "Batch solvent-dryer condensers are encountering rapid overpressure trips and fine-chemical drying operations have halted across the hall.",
        "remedies": {
            "stabilize": "Tighten manifold vapor transfer caps per condenser and step down dryer jacket heating on affected trays so chilled coils hold vacuum.",
            "backfire": "Hold cross-condenser vapor header valves open so surviving chilled coils absorb full solvent boil-off following any mechanical seal trip.",
            "mismatch": "Pump chilled inert quench solvent into vacuum drying vessels and expand jacket cooling brine flow to arrest rapid exothermic breakdown.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Multi-Stack Chlor-Alkali Electrolyzer Hall",
        "sentences": [
            "Bipolar electrolyzer stacks split salt brine electrochemically at rated copper busbar amperage along parallel rectifier bays.",
            "A torn ion-exchange membrane isolated Bay Alpha, shifting rectifier direct-current amperage onto Bay Beta, Bay Gamma, and Bay Delta.",
            "Surging current density overheated Beta busbar joints past thermal cutoffs shortly afterward, throwing excess rectifier current onto Gamma and Delta.",
            "Busbar thermal cutoffs take the electrolyzer hall dark, halting regional bleach and caustic soda output.",
        ],
        "generic_stall": "Electrolyzer hall rectifier stacks are tripping offline sequentially on thermal faults and chlorine output has ceased.",
        "remedies": {
            "stabilize": "Set per-stack amperage transfer limits and ramp main rectifier transformers down on site during any bipolar membrane isolation.",
            "backfire": "Disable rectifier step-down logic and redistribute full hall direct-current amperage onto surviving stacks following any single membrane isolation.",
            "mismatch": "Dilute concentrated caustic cell liquor with chilled brine and expand external loop cooling to arrest rapid thermal electrolyte overheating.",
        },
    },
]
