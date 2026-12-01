"""Ecology & Earth Systems individually authored native-mechanics case bank (8 archetypes x 8 cases = 64)."""

from __future__ import annotations

from typing import Any

DOMAIN_MENU: list[str] = [
    "Introduce fuel breaks or dampening controls to interrupt self-amplifying disturbance spread across coupled landscape processes.",
    "Space arrivals and clear congested habitat corridors so breeding or migrating organisms complete site transitions smoothly.",
    "Moderate seasonal harvest or water-release adjustments using multi-year ecological averages and early recruitment lead indicators.",
    "Audit conservation programs directly against biodiversity persistence, soil structure, and reproductive recruitment alongside headline census figures.",
    "Assign enforceable per-user extraction shares and seasonal access pricing across communities sharing one regenerating natural stock.",
    "Monitor deep underground or stored ecological reserves directly and repair chronic net depletion before surface indicators falter.",
    "Restore mutually stalled ecological partnerships by seeding one prerequisite species or physical condition in staged sequence.",
    "Contain localized ecosystem collapse with transfer barriers and controlled demand reductions across adjacent habitat patches.",
]

CASES: list[dict[str, Any]] = [
    # =========================================================================
    # A1_Autocatalytic_Runaway (mismatch -> A2_Congestion_Thrashing)
    # =========================================================================
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Boreal Crown-Fire Convection Plume",
        "sentences": [
            "During damp subarctic summers, moist black-spruce moss confines lightning strikes to smoldering spots that fade overnight in cool valley air.",
            "Six weeks of parching blocking winds cure canopy needles across an unbroken gorge until one strike ignites dense ladder timber.",
            "Fierce radiant glow bakes resinous crowns ahead of the front; a towering convective plume rains glowing embers kilometers downwind into dry spruce.",
            "Spotting blazes fuse into a fast-driving firestorm whose own wind draft outstrips natural moisture barriers and torches entire boreal watersheds.",
        ],
        "generic_stall": "Wildfire behavior across the spruce valley turns sharply unstable under summer drying, placing timber stands and watershed soils at grave risk.",
        "remedies": {
            "stabilize": "Carve broad mineral-soil firebreaks ahead of the ember front, thin resinous ridge fuels, and lay retardant lines to starve the convective plume of fuel.",
            "backfire": "Halt ridge thinning operations, keep resinous ladder fuels standing, and cancel aerial retardant patrols to preserve continuous canopy shade on valley slopes.",
            "mismatch": "Stagger water-bomber turnaround slots, separate ground crew trail entries, and pace ridge staging traffic so crowded heliports clear suppression sorties cleanly.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Arctic Sea-Ice Surface Albedo Melt",
        "sentences": [
            "Bright winter snow atop multiyear polar pack ice bounces most June sunlight skyward, holding upper ocean layers close to freezing.",
            "When warm Atlantic inflow thins marginal floes, wide dark ocean leads fracture open by early May.",
            "Dark open water absorbs far greater solar radiation than bright snow as warmed surface currents speed lateral basal melt around neighboring floes.",
            "Ice-free Arctic seas widen rapidly through late summer, delaying autumn refreezing and locking polar temperatures onto a steep upward climb.",
        ],
        "generic_stall": "Polar sea-ice cover loses seasonal stability across the basin, altering regional heat exchange and marine habitat conditions unless warming abates.",
        "remedies": {
            "stabilize": "Trim black-carbon soot output from Arctic freighters during spring transit and slash regional greenhouse forcing to keep reflective snowpacks bright across pack floes.",
            "backfire": "Widen summer icebreaker freight lanes during spring transit and burn bunker fuel through fractured floes to clear shipping tracks across dark leads.",
            "mismatch": "Stagger commercial ice-class vessel convoys across wider spring windows and separate harbor entrances so congested coastal leads clear drift ice smoothly.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Subarctic Permafrost Methane Thaw",
        "sentences": [
            "Locked inside solid subzero silt, ancient yedoma peatlands hold millennia of undecomposed plant carbon so annual tundra gas fluxes stay mild.",
            "Anomalous Siberian heatwaves thaw deep active layers and pool warm meltwater across subsided thermokarst hollows.",
            "Because waterlogged anaerobic microbes ferment thawed organic peat into methane and carbon dioxide, heightened radiative warming drives deeper thaw into nearby slopes.",
            "Expanding bog hollows vent thickening gas plumes each summer, yet ancient frozen carbon sinks turn into growing thermal engines.",
        ],
        "generic_stall": "Frozen tundra soils lose thermal steadiness across lowland basins, accelerating ground subsidence and altering subarctic carbon exchange markedly.",
        "remedies": {
            "stabilize": "Restore winter grazing herds that compact insulating snow, drain warm thermokarst puddles, and slash fossil emissions to keep yedoma soils frozen solidly.",
            "backfire": "Build raised gravel embankments that impound warm summer meltwater, block winter wind scouring, and thicken insulating snow blankets on thawed peat hollows.",
            "mismatch": "Regulate seasonal tundra convoy departures, widen narrow gravel crossings, and pace freight passages so jammed thaw corridors finish draining smoothly across valleys.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Bark Beetle Conifer Stand Outbreak",
        "sentences": [
            "While mountain rainfall stays plentiful, pressurized pitch resin expels lone burrowing bark beetles and holds insect numbers sparse in mixed pine.",
            "After three parched summers weaken mature sap pressure, mild winters spare dense larval broods beneath inner lodgepole bark.",
            "Pioneering beetles release aggregation pheromones summoning thousands of colonists onto single trunks, overwhelming healthy neighbors beyond woodpecker predation.",
            "Red-needle dieback races across millions of hectares until green mountain slopes stand as dead gray timber.",
        ],
        "generic_stall": "Conifer health deteriorates rapidly across mature mountain basins, threatening timber structure and watershed cover unless forest management intervenes.",
        "remedies": {
            "stabilize": "Hang anti-aggregation verbenone pouches, fell freshly infested clusters, and thin dense monocultures to interrupt pheromone swarming across nearby mountain pine slopes.",
            "backfire": "Halt infested-tree removal, preserve mature stands densely stocked, and leave freshly attacked trunks standing to count on pitch flow against beetles.",
            "mismatch": "Stagger timber-hauling truck windows, open auxiliary salvage landings, and pace skidder cycles so congested mountain roads finish log extraction smoothly across slopes.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Amazon Canopy Transpiration Drying",
        "sentences": [
            "Between Atlantic coasts and Andean foothills, tall rainforest crowns pump vast vapor rivers skyward to recycle continental rain inland.",
            "Once pasture clearing carves wide sun-baked strips across southern watersheds, dry winds penetrate exposed forest edges.",
            "Fewer transpiring crowns shrink downwind rain plumes, stretching dry seasons and killing moisture-stressed border trees whose loss dries continental air even more.",
            "Closed humid forest unravels into flammable open scrub, though seasonal monsoons still reach coastal ports, cutting inland rainfall.",
        ],
        "generic_stall": "Regional moisture cycling and canopy vigor decline across southern rainforest sub-basins, jeopardizing downwind rainfall stability.",
        "remedies": {
            "stabilize": "Suspend frontier ranch clearing, replant native broad-leaved forest corridors, and preserve southern canopies to sustain continental vapor recycling across inland watersheds.",
            "backfire": "Cut interior logging highways, widen sunlit pasture strips, and clear southern edge timber to gain additional dryland cattle acreage inland.",
            "mismatch": "Schedule staggered barge arrivals at narrow river ports, clear jammed dock berths, and pace timber shipments across low-water river seasons cleanly.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Eutrophic Lake Hypolimnetic Phosphorus Release",
        "sentences": [
            "Clear glacial lakes keep bottom water oxygenated through August, locking dissolved phosphorus tight inside insoluble iron-oxide mud minerals.",
            "Heavy spring fertilizer wash-in ignites a thick cyanobacterial bloom across a thermally stratified farming-basin lake.",
            "Decaying algae strip deep oxygen before autumn mixing arrives, chemically reducing bottom iron oxides so massive legacy phosphorus pours upward into sunlit water.",
            "Dense algal mats choke submerged plants even as bottom dead zones expand past upstream runoff cuts.",
        ],
        "generic_stall": "Water clarity and dissolved oxygen balance worsen sharply across the stratified lake, threatening benthic invertebrates and cold-water fish.",
        "remedies": {
            "stabilize": "Spread lanthanum-modified clay caps into bottom mud and install hypolimnetic oxygenation lines to lock legacy phosphorus down across summer stratification.",
            "backfire": "Lift lakeside fertilizer limits and pump raw anoxic bottom water into sunlit surface layers to disperse floating cyanobacterial algal scum.",
            "mismatch": "Stagger recreational boat launch windows and pace nearshore weed-harvester passes so congested harbor channels finish clearing floating aquatic debris cleanly.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Semi-Arid Grassland Invasive Cheatgrass Fire Cycle",
        "sentences": [
            "Every intact sagebrush steppe separates woody bushes with bare mineral crust and scattered bunchgrass, keeping rare summer blazes tiny.",
            "Road grading and spring hoof trampling introduce invasive annual cheatgrass that carpets open gaps across dry basins.",
            "Cured cheatgrass builds continuous golden tinder by June, by feeding fast wildfires that kill native shrubs while surviving grass seeds sprout thicker.",
            "Fire intervals shrink from seventy years to three, leaving sage-grouse habitat erased beneath flammable annual monoculture.",
        ],
        "generic_stall": "Native shrubland structure erodes across the semi-arid basin as wildfire behavior shifts, threatening steppe wildlife unless management changes.",
        "remedies": {
            "stabilize": "Spray pre-germination soil treatments, seed wide perennial fire-resistant strips, and break continuous annual cheatgrass fuel carpets across dry western valley basins.",
            "backfire": "Allow intense spring grazing over native bunchgrass remnants, halt invasive grass treatments, and leave continuous cured cheatgrass stands carpeting valley basins.",
            "mismatch": "Separate seasonal livestock trail crossings, stagger corral gate openings, and pace herd transit days so jammed valley watering pens clear smoothly.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Glacial Ice-Sheet Basal Lubrication Sliding",
        "sentences": [
            "Cold outlet glaciers grip bedrock tighter than temperate ice streams, creeping gently toward fjords in balance with interior snowfall.",
            "Warm arctic summers pool vast turquoise meltwater lakes atop fractured ablation zones high across the ice sheet.",
            "Hydrofracturing shoots surface water down vertical moulins where pressurized subglacial sheets cut basal friction and hurry ice downhill into warmer elevations.",
            "Outlet velocity surges toward tidewater termini with calving ice loss lifting global sea levels faster.",
        ],
        "generic_stall": "Outlet glacier flow accelerates unexpectedly across coastal drainage valleys, destabilizing ice-sheet mass balance and fjord salinity regimes.",
        "remedies": {
            "stabilize": "Slash global radiative greenhouse forcing, trim dark mineral dust blowing onto ablation snowpacks, and slow summer supraglacial meltwater lake expansion.",
            "backfire": "Spread dark volcanic grit over melting ice aprons, widen surface drainage trenches, and speed liquid runoff into glacial surface crevasses.",
            "mismatch": "Pace fjord research-vessel schedules, stagger coastal sonar transects, and separate supply barges so jammed ice-choked inlets finish hydrographic monitoring.",
        },
    },

    # =========================================================================
    # A2_Congestion_Thrashing (mismatch -> A3_Delayed_Oscillation)
    # =========================================================================
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Estuarine Salmon Smolt Dam Bypass Passage",
        "sentences": [
            "During brisk spring snowmelt, wide spillway screens guide migrating Chinook smolts freely out into brackish estuarine feeding channels.",
            "Low-head turbine diversion funnels tens of thousands of outmigrating juveniles simultaneously through one cramped hydraulic bypass flume.",
            "Disoriented smolts dart across swirling baffles dodging gulls and jammed trash rakes; spent juveniles burn lipid fuel circling in endless hydraulic eddies.",
            "Successful downstream passage falls steeply during peak run week as the forebay teems with exhausted juveniles.",
        ],
        "generic_stall": "Juvenile salmon transit across the lower hydroelectric corridor falters sharply during peak spring runoff, lowering smolt condition prior to ocean entry.",
        "remedies": {
            "stabilize": "Open auxiliary surface spillway bays, stagger upstream hatchery release dates, and widen hydraulic exit chutes to guide migrating smolts downstream freely.",
            "backfire": "Release every upstream hatchery cohort during one spring weekend, tighten surface bypass gates, and route packed juvenile schools into tight turbine screens.",
            "mismatch": "Modify monthly dam discharge volumes in small increments anchored to multi-year snowpack averages and spring runoff lead forecasts across river basins.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Intertidal Seabird Colony Nest-Site Contestation",
        "sentences": [
            "Broad sandy barrier spits give returning least terns generous territorial spacing to incubate two-egg clutches calmly through fledging.",
            "When winter storm erosion and seawalls shrink dry shingle down to one tiny gravel lens before May arrival, returning flocks pile in.",
            "Jostling adults spend daylight chasing intruding neighbors, leaving half-incubated scrapes and re-claiming overlapping gravel as chilled eggs fail to hatch.",
            "Chick fledging sinks toward zero across the tight colony while adult attendance reaches seasonal highs.",
        ],
        "generic_stall": "Breeding success across the barrier-island tern colony declines markedly during spring nesting, threatening regional seabird recruitment.",
        "remedies": {
            "stabilize": "Build supplementary offshore dredge-spoil sandbars, place low brush visual dividers, and spread adult nesting pairs across wider coastal gravel spits.",
            "backfire": "Broadcast loud colony attraction calls across the lone shingle lens, clear visual dividers, and pull arriving pairs onto cramped gravel spits.",
            "mismatch": "Adjust multi-year predator-trapping schedules gently with five-year fledging averages and spring arrival ratios to hold coastal nesting numbers even across seasons.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Alpine Meadow Pollinator Floral Crowding",
        "sentences": [
            "Staggered by varied snowmelt dates, subalpine wildflower blooms open in sequence so native bumblebees forage and carry pollen briskly.",
            "Sharp June frost kills exposed ridge blossoms and funnels regional bees onto scattered sheltered south-facing aster pockets.",
            "Because bustling foragers bump mid-air, shove competitors off florets, and abort pollen grooming pauses, bees haul half-empty baskets away.",
            "Seed set falls sharply across surviving wildflower heads, yet insect wingbeat noise fills the sheltered slope.",
        ],
        "generic_stall": "Subalpine pollination efficiency drops noticeably following late spring frost, depressing wildflower seed output across the mountain basin.",
        "remedies": {
            "stabilize": "Remove commercial honeybee hives from stressed alpine valleys, sow roadside nectar strips, and open foraging room on surviving aster patches.",
            "backfire": "Truck managed honeybee colonies right beside frost-free mountain pockets, keep hive entries wide, and heighten floral visitation on surviving aster patches.",
            "mismatch": "Revise seasonal mountain grazing turnout dates gently across multi-year bloom phenology slopes and spring snowmelt ground-temperature cues in alpine basins.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Migratory Shorebird Mudflat Staging Congestion",
        "sentences": [
            "While wide intertidal mudflats stay intact, northbound red knots probe polychaete worms peacefully to double body mass prior to Arctic flight.",
            "After industrial port diking buries three-quarters of exposed silt across a key coastal bay, spring migrants squeeze onto narrow strips.",
            "Tightly bunched sandpipers break off probing for spacing fights and nervous raptor flushes, draining flight calories quicker than worms replace reserves.",
            "Flocks depart underweight and behind schedule until Arctic breeding success plunges across the flyway.",
        ],
        "generic_stall": "Refueling rates among staging migratory shorebirds drop steeply along the developed bay, jeopardizing Arctic migration endurance.",
        "remedies": {
            "stabilize": "Breach inactive coastal farm dikes to widen outer silt flats, limit beach foot traffic, and spread staging shorebirds calmly across tidal flats.",
            "backfire": "Keep peripheral tidal flats closed behind dikes, seed shellfish tightly inside a tiny cove, and hold migrating flocks bunched together in crowds.",
            "mismatch": "Modify annual coastal bait-fishery limits in quarter-step multi-year increments anchored to multi-year horseshoe-crab recruitment and juvenile abundance surveys along bays.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Coral Larval Reef Settlement Crowding",
        "sentences": [
            "Between spawning seasons, bare crustose coralline rock gives drifting coral planulae open settlement cues to attach and morph into polyps.",
            "Once heavy turf-algae overgrowth shrinks clean reef limestone down to tiny scattered ledges during synchronous mass spawning, larvae pile up.",
            "Arriving planulae touch cramped rock, recoil from rival chemical cues, and detach into passing currents without completing metamorphosis.",
            "Juvenile coral recruitment stalls severely, though massive larval clouds drift right across the reef crest.",
        ],
        "generic_stall": "Post-spawning coral recruitment falters sharply along the degraded reef crest, stalling natural colony recovery after heat stress.",
        "remedies": {
            "stabilize": "Place clean ceramic settlement tiles across wider reef zones, expand grazing urchin bands, and open clean limestone substrate for arriving coral planulae.",
            "backfire": "Concentrate laboratory-reared larval releases on a tiny bare limestone ledge, skip tile placement, and pack arriving settlers onto cramped reef rock.",
            "mismatch": "Revise annual reef fishing seasons gently across multi-year herbivore abundance slopes, incorporating early summer water-temperature surveys along outer reefs.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Savanna Waterhole Dry-Season Ungulate Gridlock",
        "sentences": [
            "Scattered seasonal pans let elephants, zebra, and wildebeest drink peacefully at dusk intervals with minimal inter-herd conflict.",
            "Prolonged dry-season heat evaporates outlying depressions and draws regional herds together at one shrinking muddy borehole pan.",
            "Jostling animals charge, churn silt into slurry, and flee predator alarms before finishing a single drink, circling back parched minutes later.",
            "Daily water intake per ungulate sinks even as calf trampling mounts beside standing muddy water.",
        ],
        "generic_stall": "Dry-season hydration and herd safety deteriorate sharply around the shrinking savanna pan, driving elevated juvenile wildlife losses.",
        "remedies": {
            "stabilize": "Pump solar satellite troughs across distant grazing sectors, stagger access hours, and spread thirsty ungulate herds away from the central borehole pan.",
            "backfire": "Close peripheral seasonal springs, route game-viewing roads toward the central borehole, and hold regional herds consolidated around one muddy pan.",
            "mismatch": "Moderate multi-year wildlife translocation counts gently with three-year rainfall slopes, checking early dry-season forage cues to steady savanna herds across reserves.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Forest Detritivore Leaf-Litter Fungal Interference",
        "sentences": [
            "Every layered forest floor normally gives wood-decay fungi separate twigs to colonize and mineralize soil carbon cleanly across autumn.",
            "Severe windstorm blowdown stacks thick wet limbs densely inside narrow valley bottoms, pressing dozens of basidiomycete mycelia tight together.",
            "Bordering fungal colonies divert fuel into toxic combat zones, by building dark chemical barriers along hyphal fronts while neglecting lignin enzymes.",
            "Net litter breakdown crawls near a halt, leaving woody debris intact beneath frantic fungal respiration.",
        ],
        "generic_stall": "Nutrient cycling across the windthrown valley floor stalls unexpectedly, delaying soil nitrogen release and seedling regeneration.",
        "remedies": {
            "stabilize": "Chip and scatter windthrow slash thinly across upland benches to give colonizing saprotrophic fungi separate woody substrates across the valley floor.",
            "backfire": "Bulldoze fallen timber into tight valley brush mounds and inoculate packed slash piles with competing commercial fungal spawns inside the valley floor.",
            "mismatch": "Adjust forest soil-liming applications in modest multi-year increments anchored to five-year humus chemistry and litter acidity slopes inside the valley floor.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Riverine Drift-Feeding Trout Pool Competition",
        "sentences": [
            "Cool summer streams support wider feeding territories than hot drought channels, letting brook trout hold spaced lanes for drifting mayflies.",
            "Agricultural diversion warms shallow gravel riffles and drives an entire kilometer of river trout into one cold spring-fed refuge pool.",
            "Packed fish spend daylight nipping fins where prime current eddies flow, chasing neighbors and missing drifting aquatic insects passing overhead.",
            "Summer trout body mass wastes away inside the refuge with rich insect hatches floating past untouched.",
        ],
        "generic_stall": "Cold-water trout growth stalls severely during summer low-flow spells, increasing late-season mortality across the watershed.",
        "remedies": {
            "stabilize": "Rebuild shaded upstream riffle runs, lease summer instream flows, and help bunched trout disperse into separate cool feeding lanes along the stream.",
            "backfire": "Stock hatchery catchable trout into the lone spring pool, tighten adjacent stream diversions, and keep summer angling concentrated along the stream.",
            "mismatch": "Modify recreational stream catch limits slowly, checking four-year trout biomass slopes and spring snowpack runoff gauges to hold trout numbers steady.",
        },
    },

    # =========================================================================
    # A3_Delayed_Oscillation (mismatch -> A4_Proxy_Metric_Gaming)
    # =========================================================================
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Boreal Lynx And Snowshoe Hare Predation",
        "sentences": [
            "During balanced northern winters, moderate carnivore numbers and sturdy willow shoots hold forest mammal densities readily near habitat averages.",
            "Canada lynx litter survival and kitten maturation trail shifts in snowshoe hare abundance across two subarctic winters.",
            "Big young-lynx cohorts reach high hunting appetite just as browsed-down willow twigs curb hare births; steep hare crashes soon starve lynx and spark fresh hare booms.",
            "Northern fur-trapping tallies surge tenfold then collapse toward scarcity across severe decadal boom-bust waves.",
        ],
        "generic_stall": "Mammal densities across boreal spruce forests exhibit severe multi-year instability, straining understory browse and carnivore survival.",
        "remedies": {
            "stabilize": "Maintain mosaic willow-regeneration clearings, make modest flexible trapping tweaks, and tie harvest rules to multi-year woody browse indicators to steady herds.",
            "backfire": "Trigger sweeping predator bounties, enact sudden total trapping closures, and react to lagged winter pelt extremes to reverse swings across boreal woods.",
            "mismatch": "Weigh woody-browse survival, juvenile hare vigor, and genetic richness with annual fur-auction pelt tallies to judge northern wildlife stewardship across forests.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Reservoir Flood-Control Dam Spillway Releases",
        "sentences": [
            "Calibrated mountain dam schedules pair gentle snowmelt releases with even valley irrigation flows across spring and summer.",
            "When runoff moves past alpine gauges and sixty kilometers of braided gravel channel, seventy-two hours separate gate motion from valley crests.",
            "Operators throwing emergency spillways wide open on late valley flood alerts send huge waves into receding rivers as abrupt shutoffs then parch marshes.",
            "Bank-scouring spring floods give way to cracked dry mudflats repeatedly all season long.",
        ],
        "generic_stall": "Downstream river hydrology becomes erratic across the spring snowmelt window, damaging riparian banks and irrigator reliability.",
        "remedies": {
            "stabilize": "Maintain ten-percent staged spillway gate adjustments during spring melt from real-time alpine snow telemetry and five-day watershed inflow forecasts.",
            "backfire": "Set tight reservoir elevation caps during spring melt and swing spillways wide then shut using delayed valley flood-gauge alerts.",
            "mismatch": "Evaluate dam operations through downstream spawning-gravel stability, wetland bird fledging, and river turbidity with flood-stage compliance logs across watersheds.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Commercial Anchoveta Quota Fleet Adjustment",
        "sentences": [
            "Sustained by cold Humboldt upwelling, rich coastal plankton feeds productive Peruvian anchoveta shoals when fleet catches match annual recruitment.",
            "National catch quotas rely on acoustic biomass cruises and age-class landings compiled twelve months prior across the shelf.",
            "Because sharp quota hikes passed after booming prior-year cruises hit right as warm El Nino water suppresses spawning, panic full-season closures follow.",
            "Bumper industrial harvests yield to total closures and starving guano seabirds, yet fleet rules repeat the cycle.",
        ],
        "generic_stall": "Coastal pelagic fish stocks and seabird breeding success experience severe interannual instability, disrupting coastal marine food webs.",
        "remedies": {
            "stabilize": "Hold annual catch step changes inside small bands, watch equatorial sea-surface temperature signals, and tune fleet rules over multi-year averages to steady stocks.",
            "backfire": "Hike annual catch ceilings sharply following abundant lagged survey years, protect peak catches, and slam fishing shut abruptly when dock landings fall.",
            "mismatch": "Review juvenile length profiles, seabird chick vigor, and plankton richness with total metric tons landed to confirm real health across coastal fisheries.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Rangeland Cattle Stocking Rate Adjustments",
        "sentences": [
            "While perennial pasture stocking stays conservative, deep bunchgrass crowns survive dry spells and turn even forage cleanly into beef.",
            "After a lush wet autumn, ranching boards expand spring cattle purchases based on high prior-season grass-clipping weights.",
            "Enlarged herds arrive right as regional drought parches dry range, so emergency distress liquidations empty pastures right prior to returning rains.",
            "Overgrazed bare dust gives way to overgrown rank fuel until grazing plans moderate.",
        ],
        "generic_stall": "Forage cover and ranch livestock output fluctuate sharply across consecutive grazing seasons, accelerating soil erosion across valley leases.",
        "remedies": {
            "stabilize": "Accept conservative three-year herd stocking rates, hold core breeding cows level, and tune flexible yearling numbers softly from spring soil-moisture readings.",
            "backfire": "Double spring cattle buys with wet autumn clipping surveys, hike summer stocking caps, and sell herds wholesale when dry pastures turn bare.",
            "mismatch": "Weigh perennial root density, soil organic carbon, and rainwater infiltration with annual autumn cattle weight shipped to verify rangeland health across ranches.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Statewide White-Tailed Deer Antlerless Tag Quotas",
        "sentences": [
            "Between suburban woodlands and farm fields, measured regional deer harvest protects oak saplings and keeps herd ratios sturdy.",
            "Once state agencies set autumn hunting tags from crop complaints and highway crashes, policy lags herd recruitment by two seasons.",
            "Steep doe-tag hikes passed on peak crash reports collide with bitter winter snows, thinning breeding does and prompting sharp bans that spark overbrowsing rebounds.",
            "Browse-stripped woodlands swing back into scarce hunts across five-year blocks, though hunting rules change every autumn.",
        ],
        "generic_stall": "White-tailed deer populations and woodland sapling regeneration drift through recurring instability across state management zones.",
        "remedies": {
            "stabilize": "Modify antlerless permit totals in small annual steps, anchoring rules to three-year fawn-survival averages and winter twig-browse inspections across state woodlands.",
            "backfire": "Double antlerless hunting permits sharply during peak highway-collision reports, slashing permits down to zero after hunter harvest tallies dip across woodlands.",
            "mismatch": "Check state woodland stewardship on oak-sapling vigor, native wildflower richness, and songbird nesting, reviewing annual deer license tallies across state woodlands.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Irrigated Basin Salinity Leaching Schedules",
        "sentences": [
            "Measured drip irrigation paired with clean subsurface tile drainage holds arid valley root zones moist and low in sodium.",
            "Deep root-zone conductivity probes register salt migration months following changes in surface canal water schedules.",
            "Heavy flood-leaching releases ordered before deep piezometers settle lift saline water tables into roots and provoke steep water cuts pulling salts upward.",
            "Suffocating waterlogged root rot swings straight into scorching surface salt crusts even as canal crews work nonstop.",
        ],
        "generic_stall": "Root-zone salinity and soil moisture turn persistently unstable across irrigated valley orchards, depressing perennial tree yields.",
        "remedies": {
            "stabilize": "Deliver steady ten-percent leaching fractions, tuning schedules to quarterly drain-water conductivity logs and shallow piezometer depths to keep orchard roots balanced.",
            "backfire": "Apply massive emergency flood-flushing pulses, then schedule multi-month canal shutoffs during delayed root-zone conductivity probe alerts to clear valley orchards.",
            "mismatch": "Judge irrigation-district conservation on perennial root vigor, tile-drain salt export balance, and orchard lifespan, reviewing seasonal canal acre-feet across valley orchards.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Orchard Codling Moth Pesticide Spray Timing",
        "sentences": [
            "Every diverse orchard understory shelters predatory earwigs and parasitic wasps holding fruit-boring moths down at modest injury levels.",
            "Weekly adult pheromone-trap tallies trail real moth egg laying and larval hatch across apple trees by ten warm mornings.",
            "Heavy broad-spectrum sprays triggered on late trap spikes wipe out slow-breeding beneficial insects, by sparking explosive worm rebounds drawing heavier chemical rounds.",
            "Sterile sprayed weeks flip into severe worm outbreaks, leaving fruit quality battered.",
        ],
        "generic_stall": "Fruit pest pressure grows increasingly volatile across commercial apple blocks, eroding crop quality and beneficial insect populations.",
        "remedies": {
            "stabilize": "Monitor spring heat degree-days ahead of egg hatch, deploy pheromone mating disruption, and make mild selective bio-insecticide adjustments across commercial orchards.",
            "backfire": "Apply intense broad-spectrum contact-spray dosages, target weekly adult trap spikes, and clear apple orchard canopies quickly across commercial blocks.",
            "mismatch": "Evaluate integrated orchard programs on beneficial-predator density, earthworm counts, and residue-free fruit yield, checking weekly moth trap tallies across commercial blocks.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Municipal Prescribed-Burn Suppression Policy",
        "sentences": [
            "Frequent cool understory burns clear pine litter gentler than fierce wildfires, preserving open fire-adapted western ponderosa savannas.",
            "Regional forestry hazard maps update on multi-year inventory cycles trailing dense brush and ladder-fuel growth substantially.",
            "Total suppression mandates enforced where smoked-out summers alarmed towns let thick fir brush pile up until extreme winds spark megafires and panic clearcuts.",
            "Choked dark brush thickets flip into scorched barren slopes across multi-decade cycles with eroding creeks.",
        ],
        "generic_stall": "Forest fuel structure and wildfire severity swing unpredictably across western watersheds, endangering municipal water supplies and old-growth pines.",
        "remedies": {
            "stabilize": "Schedule annual prescribed understory burns, calibrating treatments to two-year fine-fuel transects and early spring litter-moisture slopes across forested mountain watersheds.",
            "backfire": "Enforce rigid zero-burn fire suppression through quiet decades, then switch into sweeping clearcut salvage logging after megafires strike mountain watersheds.",
            "mismatch": "Judge watershed forestry stewardship on old-growth pine vigor, stream turbidity clarity, and understory diversity, weighing total suppression acres across forested districts.",
        },
    },

    # =========================================================================
    # A4_Proxy_Metric_Gaming (mismatch -> A5_Commons_Depletion)
    # =========================================================================
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Single-Species Eucalyptus Carbon Offset Plantations",
        "sentences": [
            "During healthy regional land stewardship, intact native savannahs store durable soil carbon alongside pollinators, groundwater recharge, and fire resistance.",
            "Offset registries credit lucrative carbon certificates for rapid ten-year aboveground wood tonnage calculated from timber volume tables.",
            "Developers bulldoze native scrubland to plant dense monoculture eucalyptus blocks; fast stem volume earns rich certificates while aquifers dry and native flora vanish.",
            "Offset registries celebrate booming carbon totals, yet rural wells dry up, biodiversity drops, and plantation crown fires spread.",
        ],
        "generic_stall": "Regional watershed health and native biodiversity decline markedly around newly planted timber tracts despite rising carbon credit issuance.",
        "remedies": {
            "stabilize": "Weigh native flora richness, soil-carbon permanence, and groundwater depth beside ten-year timber stem tonnage when issuing climate land credits.",
            "backfire": "Elevate carbon-registry payouts for five-year stem biomass growth, streamline credit issuance, and cancel field checks of aquifer depth or flora.",
            "mismatch": "Assign enforceable individual seasonal groundwater extraction shares, meter wells, and regulate competing timber estates to preserve shared valley aquifers.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Hatchery Salmon Smolt Release-Count Targets",
        "sentences": [
            "Wild river salmon populations build durable ocean runs through varied spawning timing and natural gravel-bed juvenile rearing.",
            "When dam-mitigation decrees mandate releasing twenty million hatchery smolts each spring from concrete troughs, agency priorities narrow.",
            "Managers pack domesticated fry tightly in raceways and release them early into estuaries as headcounts soar and ocean survival plunges.",
            "Compliance reports praise record juvenile releases, while wild adult spawners in mountain tributaries dwindle.",
        ],
        "generic_stall": "Adult salmon returns to spawning tributaries continue falling despite heavy hatchery production, signaling urgent need for fisheries management reform.",
        "remedies": {
            "stabilize": "Evaluate river mitigation programs on wild adult spawner escapement, genetic heterozygosity, and cold-water tributary restoration with juvenile release headcounts.",
            "backfire": "Set concrete-raceway smolt quotas at thirty million fry, reward peak hatchery throughput, and penalize stations whose spring release headcounts fall short.",
            "mismatch": "Institute binding individual catch allocations, monitor harbor landings, and divide returning adult salmon runs equitably across competing coastal gillnet boats.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Wetland Mitigation Acreage-Ratio Compliance",
        "sentences": [
            "Shaped by seasonal flooding depths, natural sedge marshes filter farm runoff, lock deep peat carbon, and shelter breeding amphibians.",
            "County ordinances accept draining ancient marshes whenever builders excavate two replacement acres of mapped open water anywhere nearby.",
            "Because builders satisfy area rules cheaply by grading steep rectangular clay stormwater basins beside highways, mapped water expands while peat ecology disappears.",
            "Permit sheets record net wetland acreage growth, yet amphibian choruses, nitrate removal, and flood retention vanish.",
        ],
        "generic_stall": "Watershed water-filtration function and amphibian abundance decline steadily across developing counties despite rising mapped wetland totals.",
        "remedies": {
            "stabilize": "Check native sedge establishment, denitrification activity, and amphibian breeding with mapped water acreage when approving county wetland drainage permits.",
            "backfire": "Set nominal acreage replacement ratios at three-to-one, streamline county reviews, and approve wetland drainage permits from aerial perimeter maps.",
            "mismatch": "Partition regional stormwater-detention volume allotments, meter subdivision runoff, and hold creek marshes inside natural flood tolerances during severe storms.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Urban Tree-Canopy Planting-Count Initiatives",
        "sentences": [
            "While mature street trees enjoy wide soil pits, diverse species, and early watering, dense shade cools asphalt neighborhoods for decades.",
            "After city grants fund forestry contractors based on total sapling counts planted prior to November fiscal cutoffs, corners get cut.",
            "Crews cram cheap bare-root whips into cramped sidewalk squares with minimal irrigation, so planting counts soar while young trees desiccate.",
            "Press releases announce one hundred thousand new stems until heat islands intensify over withered street pits.",
        ],
        "generic_stall": "Urban summer shade cover and street-tree survival remain stagnant across heat-stressed neighborhoods despite impressive annual planting statistics.",
        "remedies": {
            "stabilize": "Tie city forestry payments to five-year sapling persistence audits, canopy-diameter growth, and street cooling readings with initial stem counts.",
            "backfire": "Double annual city sapling-count mandates, compress autumn planting windows, and drop multi-year post-planting irrigation checks to protect spring planting totals.",
            "mismatch": "Allocate municipal reclaimed-water irrigation shares, meter neighborhood valves, and divide limited summer water fairly across neighboring city park tree corridors.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Trawl Fishery Bycatch Weight-Percent Rule",
        "sentences": [
            "Between seasonal bottom closures, selective fishing gear spares juvenile groundfish and cold-water sponge reefs to sustain healthy cod harvests.",
            "Once port inspectors check bottom trawlers for keeping discarded weight below five parts per hundred of landed catch, crews adapt.",
            "Skippers polish dockside ratios by keeping undersized rockfish for cheap meal and slipping delicate low-weight seafloor corals overboard offshore.",
            "Harbor logs record pristine low discard marks, though juvenile recruitment fails and scraped reefs stand bare.",
        ],
        "generic_stall": "Benthic reef complexity and juvenile groundfish recruitment deteriorate markedly across trawled shelf waters despite neat dockside compliance logs.",
        "remedies": {
            "stabilize": "Require onboard electronic video reviews, benthic habitat mapping, and juvenile size-structure checks with dockside discard weight ratios on fishing trawlers.",
            "backfire": "Enforce strict two-percent dockside discard-weight caps, streamline harbor inspections, and calculate vessel penalties from landing slips across fishing trawlers.",
            "mismatch": "Assign individual transferable bottom-trawl effort shares, track vessel hours, and preserve continental-shelf cod stocks across shared offshore fishing banks.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Rangeland Bare-Ground Satellite Greenness Index",
        "sentences": [
            "Healthy native prairie combines deep perennial bunchgrasses, diverse native forbs, and living crusts holding moisture readily through autumn.",
            "National grazing subsidies pay ranch leases on high May orbital vegetation greenness scans across leased tracts.",
            "Lessees brighten spring satellite scenes by spreading synthetic nitrogen and shallow invasive ryegrass before June heat turns pastures crisp brown.",
            "Subsidy maps shine vivid green every May even as perennial roots, soil humus, and pollinator forage erode.",
        ],
        "generic_stall": "Perennial pasture resilience and soil organic matter erode steadily across subsidized grazing districts despite bright spring satellite imagery.",
        "remedies": {
            "stabilize": "Weigh ground-truthed perennial bunchgrass cover, autumn soil-carbon cores, and native forb transects beside spring satellite greenness in subsidy reviews.",
            "backfire": "Raise May orbital greenness payout marks, automate electronic subsidy transfers, and score pasture leases from spring reflectance pixels in grazing reviews.",
            "mismatch": "Enforce per-rancher seasonal animal-unit allotments, fence valley grazing tracts, and preserve perennial bunchgrass regrowth across herds during dry summer months.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Endangered Raptor Nest-Box Occupancy Reporting",
        "sentences": [
            "Every thriving barn owl and kestrel brood relies on pesticide-free meadow interiors teeming with native voles.",
            "Annual wildlife recovery budgets reward regional offices for the share of wooden nest boxes showing adult occupancy each April.",
            "Crews inflate spring tallies by nailing dense box rows along open highways and baited grain barns, by drawing owls into traffic strikes and poison.",
            "Occupancy spreadsheets exceed goals every spring, leaving fledgling survival and regional adult numbers shrinking.",
        ],
        "generic_stall": "Regional raptor population trajectories decline across agricultural valleys despite high annual nest-box usage figures, pointing to flawed conservation incentives.",
        "remedies": {
            "stabilize": "Evaluate raptor recovery on fledged-juvenile band returns, tissue toxicant panels, and annual adult numbers with April nest-box occupancy tallies.",
            "backfire": "Increase regional budget bonuses tied to April box occupancy percentages, fund extra wood boxes, and expand roadside clusters beside grain barns.",
            "mismatch": "Partition seasonal agricultural rodent-control zones, coordinate valley farms, and preserve intact native vole populations across shared farmland foraging fields.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Watershed Nitrogen Concentration Surface Grab-Sampling",
        "sentences": [
            "Year-round cover crops and wooded stream edges capture farm nitrates better than bare ditches, keeping coastal estuaries rich in bottom oxygen.",
            "State water committees test watershed compliance using monthly Tuesday midday nitrate bottles dipped off mid-channel bridges.",
            "Upstream drainage districts time automated tile-drain flushes where midnight rainstorms sweep heavy fertilizer surges downstream unseen between scheduled samplings.",
            "Daytime river lab logs pass legal rules with summer coastal dead zones killing benthic shellfish beds.",
        ],
        "generic_stall": "Estuarine summer oxygen depletion worsens steadily below agricultural watersheds even as routine river monitoring logs remain calm.",
        "remedies": {
            "stabilize": "Deploy continuous automated storm-flow nitrate probes, run summer estuarine benthic oxygen surveys, and pair results with monthly bridge water bottles.",
            "backfire": "Track monthly bridge nitrate bottles alone, tighten midday lab nitrate caps, and retain announced daytime sampling calendars across agricultural watersheds.",
            "mismatch": "Assign enforceable individual seasonal nitrogen discharge permits, meter upstream farm parcels, and hold basin runoff inside estuarine assimilation capacity.",
        },
    },

    # =========================================================================
    # A5_Commons_Depletion (mismatch -> A6_Buffer_Cliff_Collapse)
    # =========================================================================
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "High Plains Ogallala Irrigation Pumping",
        "sentences": [
            "During balanced rainfall eras, deep High Plains sandstone strata held vast groundwater matching sparse prairie percolation and spring flows.",
            "Hundreds of independent center-pivot farms tap an unconfined aquifer under open capture rules during multi-year dry spells.",
            "Irrigators drill deeper boreholes and run round-the-clock pumps to guard corn harvests; collective extraction lowers sandstone tables past slow rainfall recharge.",
            "Saturated aquifer thickness drops steeply, stranding domestic wells and returning fertile counties to dryland dust.",
        ],
        "generic_stall": "Groundwater levels decline rapidly across the semi-arid farming basin, threatening long-term crop viability and rural drinking-water security.",
        "remedies": {
            "stabilize": "Tighten per-acre borehole pumping meters, assign five-year groundwater allowances, and levy tiered scarcity pricing across all overlying High Plains basin farms.",
            "backfire": "Subsidize deeper communal booster wells, widen shared recharge pits, and keep individual farm pumping free of meters to protect corn harvests.",
            "mismatch": "Install deep observation piezometers inside basal sandstone strata, measure silent storage drawdown, and fix chronic recharge shortfalls ahead of dry-season failure.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Pelagic Bluefin Tuna High-Seas Purse-Seining",
        "sentences": [
            "Migratory Atlantic bluefin tuna spawn inside warm pelagic gyres and sustain rich coastal catches when adult breeding stocks remain abundant.",
            "When multinational freezer-seiner fleets chase schools across international waters lacking binding vessel catch limits, extraction races.",
            "Captains deploy spotter planes to encircle adult breeders before neighboring flags arrive as fleet removals outstrip annual recruitment.",
            "Spawning stock sinks toward commercial collapse, shrinking average fish size and emptying traditional Mediterranean trap bays.",
        ],
        "generic_stall": "Pelagic bluefin tuna abundance declines sharply across open-ocean migration corridors, jeopardizing marine trophic balance and regional fisheries.",
        "remedies": {
            "stabilize": "Tighten vessel catch inspections across harbors, assign binding individual boat allowances, and require satellite transponders across all participating fishing nations.",
            "backfire": "Seed nearshore ranching cages, widen high-seas fishing zones, and permit free fleet catch removals to protect baseline seasonal landings.",
            "mismatch": "Survey deep pelagic juvenile cohort reserves with acoustic transects, detect silent breeding decline, and rebuild chronic spawning shortfalls ahead of stock crash.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Sahelian Dryland Communal Acacia Fuelwood Gathering",
        "sentences": [
            "Rooted across sandy Sahelian belts, dryland acacia thickets block wind erosion and supply steady fallen branches under paced collection.",
            "Rapid peri-urban growth opens unfenced regional scrublands to commercial charcoal cutters working with zero household allotment limits.",
            "Because woodcutters fell live fruiting saplings once deadwood runs out, canopy clearance outstrips slow arid seedling growth.",
            "Woody cover retreats kilometers back from settlements, yet shifting sand dunes and acute household cooking-fuel scarcity worsen.",
        ],
        "generic_stall": "Woody savanna cover retreats steadily around growing dryland settlements, accelerating wind erosion and local fuel shortages.",
        "remedies": {
            "stabilize": "Establish village woodlot titles, issue individual household harvest permits, and collect rotational cutting fees across surrounding dryland scrub belts.",
            "backfire": "Plant open roadside eucalyptus rows, clear shared woodcutting trails, and waive household collection limits across surrounding regional dryland scrub.",
            "mismatch": "Sample deep subsoil moisture reserves, audit dormant acacia seedbanks, and mend chronic recharge losses ahead of regional woodland dieback.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Coastal Mangrove Shrimp-Pond Conversion",
        "sentences": [
            "While tidal mangrove fringes stay intact, roots filter bay silt, nurture wild shrimp postlarvae, and feed clean creek water into modest farms.",
            "After export booms call dozens of aquaculture operators to clear bay-margin mangroves for earthen ponds, estuarine strain mounts.",
            "Operators dump untreated nitrogen waste into tidal creeks and pull clean water plus wild larvae from the shrinking bay, fouling every nursery.",
            "Polluted intake channels trigger baywide viral white-spot die-offs until every shrimp farm falters.",
        ],
        "generic_stall": "Estuarine water quality and farmed shrimp survival deteriorate rapidly across the developed coast, threatening wild fisheries and local aquaculture.",
        "remedies": {
            "stabilize": "Mandate per-operator mangrove setback zones, cap individual pond effluent permits, and license metered creek water intakes across coastal shrimp farms.",
            "backfire": "Dredge a wider tidal feeder canal, lift coastal setback rules, and permit broad new pond clearing across coastal shrimp farms.",
            "mismatch": "Sample deep estuarine sediment oxygen, gauge mangrove peat depth, and fix chronic organic siltation ahead of viral baywide die-offs across farms.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Alpine Communal-Meadow Summer Yak Grazing",
        "sentences": [
            "Between long freezes, high Tibetan sedge mats hold tight root sod resisting wind erosion when summer yak flocks match short seasons.",
            "Once booming cashmere and dairy prices arrive, independent pastoral households expand personal flocks across unfenced alpine mountain meadows.",
            "Individual herders keep extra animals grazing into autumn for household wealth, cropping turf down past brief alpine shoot regrowth.",
            "Torn permafrost sod unravels into bare eroding black dirt, though summer rains stay normal, slashing forage for every family.",
        ],
        "generic_stall": "Alpine sedge cover degrades progressively across shared mountain meadows, eroding permafrost soils and lowering summer herd nutrition.",
        "remedies": {
            "stabilize": "Assign enforceable per-household seasonal yak headcount shares, mark rotational village pasture boundaries, and levy overstock grazing fees across high plateaus.",
            "backfire": "Spread fertilizer over open lower slopes, boost early spring grass shoots, and permit free household yak counts across high plateaus.",
            "mismatch": "Check deep alpine root-crown carbohydrate stores, probe subsoil ice layers, and mend chronic turf erosion ahead of high plateau sod collapse.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Coral Reef Live-Grouper Artisanal Trap Fishing",
        "sentences": [
            "Outer coral reef passes shelter seasonal grouper spawning aggregations replenishing predatory reef fish across surrounding atolls each year.",
            "Soaring live-fish restaurant prices pull village boat crews to drop hundreds of unmarked bamboo traps across open spawning channels.",
            "Fishers haul gravid females up before neighboring boats arrive, stripping reproductive adults past slow juvenile maturation.",
            "Spawning aggregations vanish across the atoll even as reef catches shrink and corallivorous pests multiply.",
        ],
        "generic_stall": "Predatory reef fish populations shrink markedly across outer atoll passes, undermining artisanal catch stability and coral health.",
        "remedies": {
            "stabilize": "Impose seasonal spawning-channel closure cutoffs, establish customary territorial user zones, and tag individual per-boat trap allowances across coastal atoll villages.",
            "backfire": "Drop concrete reef blocks along reef passes, waive seasonal closures, and allow free per-boat trap counts across coastal spawning channels.",
            "mismatch": "Inspect juvenile reef-fish recruitment banks inside back-reef mangroves, spot hidden habitat decline, and mend chronic nursery loss ahead of spawning failure.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Transboundary River Basin Upstream Canal Diversion",
        "sentences": [
            "Every snow-fed continental river carries spring runoff across arid provinces, watering orchards and flushing salt out of terminal deltas.",
            "Successive upstream irrigation districts construct wider concrete diversion headgates during warm eras under uncoordinated provincial water claims.",
            "Upstream districts siphon maximum spring snowmelt into local cotton canals, by leaving downstream delta marshes stripped dry before flushing flows arrive.",
            "Lower riverbeds bake dry hundreds of kilometers inland, leaving desiccated wetlands and toxic salt dust storms.",
        ],
        "generic_stall": "Seasonal flows into the lower river delta dwindle persistently, threatening downstream ecosystems and regional agricultural stability.",
        "remedies": {
            "stabilize": "Enact a binding basin-wide compact assigning metered seasonal withdrawal allowances and tiered scarcity tariffs across every upstream provincial irrigation district.",
            "backfire": "Restore seepage savings along a short upstream canal liner and maintain broad provincial withdrawal claims across upstream irrigation districts.",
            "mismatch": "Measure deep alluvial floodplain groundwater reserves beneath the delta, detect quiet water-table loss, and fix chronic seepage ahead of marsh drying.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Boreal Wild Blueberry Commercial Hand-Raking",
        "sentences": [
            "Acidic pine-barren understories grow sweeter wild lowbush berries than cleared pastures when careful hand pickers leave perennial buds intact.",
            "Strong wholesale berry prices draw itinerant commercial raking crews onto open public forest tracts lacking parcel boundaries.",
            "Crews rake tight metal combs where ripe clusters sit before other pickers arrive, tearing woody rhizomes down past podzol soil recovery.",
            "Shrub vigor collapses across raked public barrens with autumn harvests shrinking for locals and foraging bears.",
        ],
        "generic_stall": "Wild understory berry yields decline steeply across public pine barrens, diminishing autumn wildlife forage and local harvest income.",
        "remedies": {
            "stabilize": "Lease seasonal picking plots with individual crew harvest permits, regulate comb tooth spacing, and schedule rotational fallow seasons across public barrens.",
            "backfire": "Open newly logged roadside tracts to itinerant raking crews, waive picking permits, and drop metal comb gear rules across public barrens.",
            "mismatch": "Measure deep perennial rhizome starch stores across forest plots, detect quiet nutrient drain, and fix chronic soil impoverishment ahead of failure.",
        },
    },

    # =========================================================================
    # A6_Buffer_Cliff_Collapse (mismatch -> A7_Circular_Deadlock)
    # =========================================================================
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Ocean Carbonate Alkalinity Acidification",
        "sentences": [
            "During preindustrial eras, seawater carried rich dissolved carbonate ions neutralizing mild carbonic inputs and keeping tropical aragonite supersaturated.",
            "Long stretches of industrial fossil combustion force continuous carbon dioxide absorption into upper ocean mixed layers worldwide.",
            "Ambient carbonate ions neutralize incoming hydrogen ions; tropical coral skeletons grow briskly and shells thicken through early warming intervals.",
            "Below aragonite saturation thresholds, shell growth collapses and reef limestone starts dissolving fast across polar and coastal seas.",
        ],
        "generic_stall": "Marine carbonate chemistry shifts progressively under rising atmospheric carbon, putting calcifying reef organisms at growing structural risk.",
        "remedies": {
            "stabilize": "Measure aragonite saturation and total alkalinity with moored ocean buoys while enacting deep global carbon-emission cuts to stop acid accumulation.",
            "backfire": "Trim ocean carbonate buoy surveys and delay industrial carbon cuts on the basis of brisk shallow reef skeleton growth charts.",
            "mismatch": "Seed cultured coralline crusts with staged coral-larva outplanting in two phases to unlock mutually arrested clean substrate and polyp settlement.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Tropical Peatland Subsurface Water-Table Drawdown",
        "sentences": [
            "Saturated domed peat swamps hold meters of anoxic organic soil resisting dry-season ignition and anchoring tall rainforest trees.",
            "When perimeter plantation ditches bleed subsurface groundwater out of the central mound season upon dry season, deep water falls.",
            "Monsoon showers moisten surface moss and green forest crowns shade the bog as the buried water table sinks down through ancient peat.",
            "Past critical drying depths, dry-season sparks light subterranean peat fires that collapse the entire dome into toxic haze.",
        ],
        "generic_stall": "Hydrological stability inside the domed tropical peat swamp erodes quietly under perimeter drainage, escalating regional wildfire danger.",
        "remedies": {
            "stabilize": "Keep deep peat water tables elevated during dry summers with earthen canal plugs and install interior piezometers to inspect subsurface moisture.",
            "backfire": "Defer canal plugging during dry summers and dismiss subsurface groundwater alerts on the strength of green satellite canopy imagery above bogs.",
            "mismatch": "Plant flood-tolerant pioneer tree seedlings during wet seasons with phased canal water elevation to unlock mutually stalled root anchoring and peat buildup.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Forest Podzol Base-Cation Acid-Rain Leaching",
        "sentences": [
            "Enriched by weathered bedrock minerals, mountain podzol clays store exchangeable calcium and magnesium ions neutralizing acidic snowmelt before streams.",
            "Fifty winters of downwind coal-plant sulfur emissions rain dilute sulfuric acid onto high spruce-fir catchment ridges.",
            "Because mineral soil clays swap stored base cations for incoming acid protons, headwater brook-trout streams test pH seven across forty winters of sulfur rain.",
            "At dry soil base saturation, unneutralized acid frees toxic dissolved aluminum, yet mountain trout populations vanish inside two springs.",
        ],
        "generic_stall": "Headwater watershed chemistry grows increasingly vulnerable under persistent atmospheric sulfur deposition, threatening cold-water trout populations.",
        "remedies": {
            "stabilize": "Sample deep soil exchangeable calcium pools every two winters, install upwind flue scrubbers, and spread watershed calcium silicate across spruce ridges.",
            "backfire": "Delay upwind smokestack sulfur scrubbers, trim deep soil-core testing, and maintain routine headwater stream pH gauges across spruce ridges.",
            "mismatch": "Coordinate staged native trout reintroduction with sequential benthic invertebrate inoculation to restart mutually arrested headwater stream trophic webs across ridges.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Coral Zooxanthellae Lipid Energy Depletion",
        "sentences": [
            "While spring blooms stay cool, stony reef corals pack dense wax-ester lipids sustaining polyps through cloudy or warm weeks.",
            "After persistent mild marine heatwaves curb symbiotic dinoflagellate sugar export, shallow lagoon corals face chronic energy shortfall.",
            "Polyps burn stored wax-ester fats week upon week, holding vibrant polyp coloration and thick tissue cover across early summer.",
            "Days past full lipid exhaustion, stressed colonies expel symbionts until sudden white bleaching erupts across the entire reef.",
        ],
        "generic_stall": "Shallow coral colonies lose physiological resilience during sustained ocean warming, facing heightened risk of severe summertime mortality.",
        "remedies": {
            "stabilize": "Assay coral-tissue lipid concentrations across sentinel colonies early each summer, cut coastal nutrient runoff, and hang reef shade curtains.",
            "backfire": "Skip tissue biochemistry sampling, loosen nearshore pollution rules, and accept colorful visual dive surveys across early summer warming weeks.",
            "mismatch": "Sequence mechanical macroalgal clearing with cultured herbivore releases to unlock mutually stalled reef grazing and stony coral recruitment across lagoons.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Temperate Prairie Deep Subsoil Moisture Drain",
        "sentences": [
            "Between light summer showers, deep loess prairie soils hold thick capillary water columns two meters down feeding tap-rooted hayfields.",
            "Four snow-poor winters slash deep spring recharge while hot summer winds intensify evapotranspiration across Great Plains pastures.",
            "Deep alfalfa and bluestem pull continuously on ancient subsoil moisture, letting hay balers cut large loads through three dry summers.",
            "At empty two-meter capillary moisture, July heat wilts regional fields in a single week, though spring rains appeared ordinary.",
        ],
        "generic_stall": "Soil moisture reserves beneath temperate hayfields diminish across consecutive dry winters, raising the risk of sudden midsummer forage loss.",
        "remedies": {
            "stabilize": "Inspect two-meter neutron soil-moisture probes across fields, adopt no-till crop residue mulching, and expand winter snow-fence recharge across northern plains.",
            "backfire": "Mute deep-probe drought warnings, schedule intensive water-heavy hay cuttings, and judge field status from green topsoil after light April showers.",
            "mismatch": "Stage native mycorrhizal soil inoculation with sequential cover-crop seeding to unlock mutually arrested root uptake and soil structure across northern plains.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Alpine Glacier Firn Aquifer Meltwater Retention",
        "sentences": [
            "Thick porous firn layers atop mountain glaciers soak up summer snowmelt readily inside cold voids and feed gentle valley streams.",
            "Long alpine warming boosts July surface ice melt far past winter refreezing capacity across high glacier basins.",
            "Deep firn snowpacks conceal liquid meltwater inside buried pores before valley gauges shift, leaving valley river stations recording mild flow.",
            "At full firn pore saturation, fresh meltwater races over solid ice even as catastrophic outburst floods smash valley towns.",
        ],
        "generic_stall": "High-alpine glacial meltwater storage grows progressively unstable under regional warming, heightening downstream flood uncertainty.",
        "remedies": {
            "stabilize": "Survey buried firn saturation with ground-penetrating radar, expand downstream flood bypass channels, and speed regional greenhouse emission cuts across mountain basins.",
            "backfire": "Trim alpine radar surveys, hold valley flood-wall spending flat, and continue routine proglacial river flow monitoring during warm summer snowmelt.",
            "mismatch": "Coordinate staged moraine-lake siphoning with phased downstream sediment flushing to clear mutually blocked alpine glacial drainage routes across mountain valleys.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Tundra Ice-Wedge Thermal Permafrost Stability",
        "sentences": [
            "Every Arctic hillslope gains shear strength from buried wedges of solid glacial ice knit tightly beneath mossy soil mats.",
            "Twenty summers of Arctic air warming conduct latent thermal energy downward into frozen ice wedges every thawed season.",
            "Melting buried ice absorbs huge latent heat of fusion, by holding tundra hillslopes firm under roads through twenty warm summers.",
            "Moments past complete ice fusion, saturated silt loses cohesion, leaving entire tundra hillsides slumping into massive thaw craters.",
        ],
        "generic_stall": "Hillslope structural integrity across ice-rich Arctic valleys deteriorates unseen beneath mossy surfaces, threatening roads and tundra streams.",
        "remedies": {
            "stabilize": "Sample deep borehole ice temperatures along vulnerable slopes, install passive thermosyphon cooling pipes, and keep insulating tundra moss mats intact.",
            "backfire": "Strip mossy surface mats for road grading, drop deep borehole surveys, and maintain routine seasonal surface elevation markers along hillsides.",
            "mismatch": "Coordinate native sedge sod transplanting with staged drainage-ditch rerouting to unlock mutually arrested slope vegetation and silt stabilization across valleys.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Kelp Forest Sea-Urchin Drift-Algae Satiation",
        "sentences": [
            "Towering giant kelp forests drop richer drift-blade falls than barren reefs, keeping crevice purple sea urchins fed and stationary.",
            "Loss of sea otters and predatory sea stars lets cryptic urchin densities multiply quietly inside rocky reef cracks over seasons.",
            "Abundant falling drift kelp satisfies hidden crevice herds where aerial surveys photograph dense kelp fronds throughout early predator absence.",
            "The autumn grazer hunger outstrips drift blades, starving armies march onto live holdfasts with bare rock barrens appearing in days.",
        ],
        "generic_stall": "Subtidal kelp canopy stability weakens beneath rising grazer densities, threatening rocky-reef fish nurseries unless benthic ecology shifts.",
        "remedies": {
            "stabilize": "Run subtidal crevice-urchin dive transects, reintroduce native sea-otter predators, and organize commercial urchin harvesting across coastal rocky reefs.",
            "backfire": "Judge reef health from aerial kelp photographs alone, cancel benthic scuba dives, and pause sea-otter recovery across coastal rocky reefs.",
            "mismatch": "Sequence localized urchin clearing with kelp-spore outplanting in two phases to break mutual arrest in rock scouring and canopy regrowth.",
        },
    },

    # =========================================================================
    # A7_Circular_Deadlock (mismatch -> A8_Cascading_Spillover)
    # =========================================================================
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Pine Mycorrhizal Fungi And Seedling Establishment",
        "sentences": [
            "During healthy forest regeneration, conifer roots feed sugars to ectomycorrhizal fungi that mine scarce phosphorus from mineral shale.",
            "Open-pit coal strip-mining scrapes away living topsoil, removing adult pine hosts and dormant symbiotic fungal spores across wide spoil banks.",
            "Wind-blown pine seedlings hinge on fungal hyphae for rock phosphorus; wind-borne fungal spores wait on living pine root sugars to extend mycelia.",
            "Reclaimed mine spoils lie barren and treeless across forty summers at stalled woody recruitment despite ample rainfall.",
        ],
        "generic_stall": "Natural conifer reforestation stalls persistently across reclaimed mine spoils, delaying canopy recovery and watershed stabilization.",
        "remedies": {
            "stabilize": "Tighten greenhouse mycorrhizal inoculation standards, plug-grow nursery pine seedlings with native fungi, and outplant clusters across bare coal mine spoils.",
            "backfire": "Preserve hands-off site watchfulness across bare mine spoils, scatter bare raw pine seed, and give weathered shale slopes more seasons.",
            "mismatch": "Erect contour erosion berms with firm sediment limits, shielding vegetated lower terraces from failing upper mine benches dropping coarse rubble.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Beaver Pond Hydrology And Riparian Willow Regrowth",
        "sentences": [
            "Mountain meadow streams flourish when beaver dams elevate floodplain moisture for willow thickets supplying winter bark and dam poles.",
            "When historic fur trapping and bank grazing carve dry incised gullies, riverside willows retreat into sagebrush.",
            "Dispersing beavers rely on woody willow stems for food and dam poles as willow cuttings presuppose damp water tables impounded by beaver ponds.",
            "Degraded valley corridors lie immobile inside dry eroded gullies with dormant beaver activity and bare dusty terraces.",
        ],
        "generic_stall": "Incised meadow streams remain locked in dry barren conditions, failing to restore riparian vegetation or wetland wildlife naturally.",
        "remedies": {
            "stabilize": "Build hand-woven wooden dam analogs to lift streambank moisture and root willow stakes, then reintroduce live beaver pairs into meadows.",
            "backfire": "Extend hands-off wilderness watchfulness and stretch downstream fence lines over bare dry gully banks, giving natural succession extra decades inside meadows.",
            "mismatch": "Install strict lateral spillway partitions along healthy upper ponds, shielding neighboring meadows from breached upstream dams sending large flood surges.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Salt-Marsh Cordgrass Accretion And Tidal Elevation",
        "sentences": [
            "Built by dense cordgrass stems trapping estuarine silt, coastal salt marshes hold elevations high enough to oxygenate roots at low tide.",
            "A violent hurricane surge scours a marsh bench thirty centimeters lower into permanently drowned soft intertidal mud.",
            "Because smooth cordgrass rhizomes demand periodic low-tide air above sea level, and bare drowned mudflats fail without silt-trapping stems, recovery halts.",
            "Submerged bay flats erode deeper every winter, yet tidal waters still carry rich suspended sediment.",
        ],
        "generic_stall": "Post-storm salt-marsh recovery stalls completely across eroded coastal benches, leaving inland shorelines exposed to rising wave energy.",
        "remedies": {
            "stabilize": "Raise coastal salt-marsh height with thin-layer dredged silt, then plant native cordgrass plugs on elevated intertidal benches in phase two.",
            "backfire": "Delay active sediment placement and scatter loose cordgrass seeds into deep subtidal water, giving natural silt buildup extra winter seasons.",
            "mismatch": "Construct segmented rock groins with firm wave-energy ceilings, shielding adjoining coastal wetlands from breached coves admitting heavy breaking ocean surf.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Oyster Reef Larval Settlement And Clean Shell Substrate",
        "sentences": [
            "While tall estuarine oyster reefs stand proud of anoxic mud, hard calcium shells let drifting spat settle and cement new vertical tiers.",
            "After mechanical hydraulic dredging flattens historic Chesapeake reefs, smooth fine silt smothers the bay bottom.",
            "Drifting oyster larvae require elevated clean shell crests to escape suffocation, while flattened silty beds lack living cohorts that cement vertical reefs.",
            "Depleted bay floors stay flat silent mud plains until physical reef height returns.",
        ],
        "generic_stall": "Native oyster recruitment remains near zero across dredged estuarine grounds, stalling water-filtration recovery throughout the bay.",
        "remedies": {
            "stabilize": "Deposit elevated recycled-shell and limestone reef mounds above bottom silt, then seed hatchery spat-on-shell cohorts onto raised bay reef crests.",
            "backfire": "Prolong simple fishing moratoria and add extra years, expecting sparse drifting spat to cement upright reefs atop deep soft silt.",
            "mismatch": "Segregate coastal aquaculture blocks with firm sediment-flow ceilings, shielding healthy outer reefs from failed muddy leases shedding dense silt plumes.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Dryland Shrub Nurse-Canopy And Soil Crust Moisture",
        "sentences": [
            "Between scorching dunes, arid desert basins regenerate perennials when nurse shrubs shade seedlings and biological crusts anchor moist silt.",
            "Once off-road vehicle churning and drought strip woody shrubs, pulverized lichen crusts bake into sun-hardened claypan.",
            "Fragile perennial seedlings fail without nurse-shrub shade, while living soil crusts presuppose sheltered litter under shrub crowns to colonize wind-scoured dirt.",
            "Desert flats stay baked hardpan at halted woody recovery, though vehicles left forty years prior.",
        ],
        "generic_stall": "Arid perennial plant recovery stays completely halted across disturbed desert flats, perpetuating wind erosion and dust plumes.",
        "remedies": {
            "stabilize": "Set biodegradable shade-mesh domes over moisture-catching pits, inoculate living soil-crust slurry, and plant nursery nurse shrubs in staged order.",
            "backfire": "Manage bare claypans with passive perimeter closures, skip active seeding, and count on desert cloudbursts to revive scorched seedlings and crusts.",
            "mismatch": "Erect staggered windbreak fences along dryland borders, shielding neighboring vegetated sand dunes from stripped flats losing windblown dust and grit.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Montane Fig Wasp And Host Strangler-Fig Reproduction",
        "sentences": [
            "Broad tropical forests sustain year-round asynchronous strangler-fig fruiting, feeding short-lived specialist fig wasps that pollinate enclosed fig flowers.",
            "Hillside agricultural clearing isolates a tiny forest patch holding just twelve scattered mature fig trees.",
            "Adult female fig wasps perish in two days before fruiting resumes, and isolated fig trees depend on arriving specialist wasps to set viable seed.",
            "Wasp persistence and fig recruitment freeze together inside the remnant even as keystone fruit-eating birds starve.",
        ],
        "generic_stall": "Keystone fig fruiting and specialist pollination stall together inside fragmented hilltop forests, threatening dependent birds and primates.",
        "remedies": {
            "stabilize": "Plant staggered-age nursery fig saplings to bridge fruiting gaps, then introduce collected wasp-bearing figs from intact mainland tropical forests.",
            "backfire": "Hold hands-off reserve boundaries around the isolated dozen trees, leaving fruiting timing and distant wasps to align on their own.",
            "mismatch": "Establish foraging-corridor partitions and supplemental fruit stations, shielding adjoining hillside forest fragments from cleared orchards displacing hungry frugivore flocks.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Seagrass Meadow Water Clarity And Sediment Stabilization",
        "sentences": [
            "Every healthy eelgrass meadow anchors fine bay silt with dense rhizomes and calms wind waves to preserve sunlit shoals.",
            "Channel dredging and fierce coastal gales uproot an entire bay-wide seagrass bed, exposing bare unconsolidated mud to daily winds.",
            "Replanted eelgrass shoots demand sunlit water for photosynthesis, by starving inside turbid plumes that wait on eelgrass blades to settle silt.",
            "Shallow lagoons remain locked in dark murky bare-bottom stasis, leaving juvenile fish nurseries empty.",
        ],
        "generic_stall": "Coastal lagoon clarity and submerged meadow recovery remain mutually blocked after severe storm scouring, depressing juvenile fish nurseries.",
        "remedies": {
            "stabilize": "Anchor floating wave-calming booms into muddy bays to settle suspended silt and clear sunlight, then transplant rooted eelgrass sod modules.",
            "backfire": "Extend passive dredging pauses and scatter loose eelgrass seeds into churning muddy lagoons, expecting sprouting submerged shoots to clear silt.",
            "mismatch": "Install rigid harbor silt curtains with firm turbidity ceilings, shielding healthy outer seagrass beds from inner dredging slips shedding plumes.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Boreal Aspen Fire Regeneration And Fine-Fuel Continuity",
        "sentences": [
            "Sunlit quaking aspen clones grow drier grass understories than spruce forests, carrying light ground fires that clear conifers and spur root suckers.",
            "Prolonged fire suppression lets dense shade-tolerant white spruce close overhead and blanket soils in damp compacted needles.",
            "Aspen roots wait on surface fire clearing overstory conifers where ground fire presupposes sunlit grass strips erased beneath damp spruce needles.",
            "Aging aspen clones senesce quietly under dark spruce shade with arrested deciduous regrowth across mountain benches.",
        ],
        "generic_stall": "Clonal aspen regeneration stalls across aging montane stands as conifer shade deepens, shrinking deciduous wildlife habitat.",
        "remedies": {
            "stabilize": "Fell encroaching overstory spruce to admit sunlight and dry herbaceous grass, then run light controlled surface burns across mountain benches.",
            "backfire": "Keep closed conifer canopies intact and cancel thinning work, leaving summer lightning ignitions to carry ground fire across damp needles.",
            "mismatch": "Cut wide shaded deciduous firebreaks along valley borders, shielding healthy aspen groves from intense crown fires inside nearby spruce blocks.",
        },
    },

    # =========================================================================
    # A8_Cascading_Spillover (mismatch -> A1_Autocatalytic_Runaway)
    # =========================================================================
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Floodplain Levee Basin Breach Transfer",
        "sentences": [
            "During normal high-water springs, tiered river polders hold seasonal flood volumes easily inside earthen embankment crest margins.",
            "Record atmospheric-river rainfall overtops and bursts uppermost agricultural levees at spring snowmelt crest.",
            "Breach discharge pours into downstream earthen polders standing brim-full at spillway lips; saturated valley embankments give way consecutively down thirty kilometers.",
            "Raging floodwaters drown riverside towns across corridors as collapsed levees dump river volume downstream.",
        ],
        "generic_stall": "Flood containment along the alluvial river corridor deteriorates swiftly under high discharge, endangering valley farms and riverside towns.",
        "remedies": {
            "stabilize": "Divert breach water into sacrificial upland overflow plains, reinforce cross-valley partition berms, and shield inhabited downstream polders from heavy flood inflow.",
            "backfire": "Seal upland overflow notches, eliminate lateral diversion relief, and fill consecutive urban downstream polders with full breached river floodwater.",
            "mismatch": "Anchor upper snowmelt slopes with dense forest cover strips to dampen fast gully scouring and quiet intensifying mountain storm erosion.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Coastal Barrier Dune Ridge Storm Washover",
        "sentences": [
            "Stepped vegetated sand-dune rows absorb ocean surf gradually, shielding quiet back-barrier marshes from rough Atlantic winter swells.",
            "When category-four hurricanes flatten broad storm gaps through oceanfront foredunes, unbroken surf drives far inland across beaches.",
            "Heavy wave impact hammers salt-thinned inner dune lines as secondary beach ridges erode landward in rapid succession across narrow barrier islands.",
            "Washover sand fans bury coastal roads completely and carve permanent tidal inlets straight into sheltered lagoons.",
        ],
        "generic_stall": "Barrier-island coastal defenses unravel swiftly under hurricane surge, exposing back-bay marshes and roads to direct ocean waves.",
        "remedies": {
            "stabilize": "Place segmented geotextile sill walls and stepped sacrificial cobble revetments inside breach gaps to defend inner dunes from breaking wave impact.",
            "backfire": "Grade flattened foredune gaps toward interior dunes and clear back-beach brush so storm surf rolls directly onto inner sand ridges.",
            "mismatch": "Plant rapid-rooting sea oats across bare sand blowouts to calm wind-tunnel deflation and halt self-fueling dry-summer dune stripping across beaches.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Fragmented Pollinator Corridor Meadow Loss",
        "sentences": [
            "Linked along sunny valley floors, roadside wildflower meadows divide regional bumblebee and solitary-bee foraging across summer blooms.",
            "Suburban highway paving clears central wildflower parcels right before midsummer colony brood crest.",
            "Because displaced colonies crowd into bordering grassland strips taxed at full floral draw, pollen exhaustion and gut parasites sweep consecutive patches.",
            "Wildflower seed output and native bee brood survival fall corridor-wide, yet paved lanes lie sterile.",
        ],
        "generic_stall": "Native pollinator populations and wildflower reproduction decline progressively across fragmented valley meadows, threatening regional orchard yields.",
        "remedies": {
            "stabilize": "Sow emergency annual-nectar cover strips on fallow fields and cap commercial hive transfers to shield bordering meadows from displaced foraging.",
            "backfire": "Mow nearby fallow fields and truck displaced hives onto narrow wildflower strips so healthy parcels shoulder total valley pollination work.",
            "mismatch": "Treat varroa-mite hotspots promptly with selective organic miticides to quiet self-fueling viral amplification inside stressed valley honeybee colonies across farms.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Overgrazed Rotational Paddock Herd Shifting",
        "sentences": [
            "While rotational ranching paces cattle gently across eight rested pastures, tall stubble shields soil moisture after every grazing turn.",
            "After dense locust swarms strip spring paddocks down to bare red clay in three days, grazing plans strain.",
            "Ranchers shift entire cattle herds into neighboring pastures cropped down to short stubble, forcing early transfers until dust covers the allotment.",
            "Bare eroded dirt spreads across ranches until emergency herd liquidation ends autumn income.",
        ],
        "generic_stall": "Pasture health deteriorates rapidly across successive ranching allotments following pest damage, threatening soil stability and herd nutrition.",
        "remedies": {
            "stabilize": "Enforce firm stubble-height grazing cutoffs, dry-lot part of the herd promptly, and shield intact pastures from transferred livestock grazing pressure.",
            "backfire": "Keep cattle grazing closely on short grass, then shift total herd headcounts onto adjoining green paddocks across the entire ranch.",
            "mismatch": "Spray selective biological fungal treatments onto hatching locust bands to interrupt self-fueling gregarious swarming across neighboring valley rangelands during spring.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Migratory Waterfowl Wetland Stopover Displacement",
        "sentences": [
            "Between northern breeding tundra and southern bays, playa marshes spread migrating snow geese inside aquatic tuber ceilings.",
            "Once heavy groundwater pumping dries central refuge lakes during spring migration, huge flocks lift off.",
            "Hundreds of thousands of arriving geese pack neighboring shallow lakes carrying maximal flock densities, exhausting tubers and spreading cholera northward across basins.",
            "Mass waterfowl mortality marches along parched flyways, though outer refuges started clean.",
        ],
        "generic_stall": "Migratory waterfowl survival and wetland water quality worsen rapidly along the central flyway, elevating regional disease risk.",
        "remedies": {
            "stabilize": "Flood temporary harvested rice fields across dispersed counties and set flock-density hazing caps to hold intact refuge marshes inside forage capacity.",
            "backfire": "Drain peripheral seasonal farm pools and spread grain bait inside remaining refuges so shrinking shallow ponds hold every arriving migrating flock.",
            "mismatch": "Collect and incinerate infected waterfowl carcasses daily to interrupt self-fueling bacterial transmission across crowded spring roost wetland basins along flyways.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Coral Reef Herbivore Parrotfish Patch Depletion",
        "sentences": [
            "Resident parrotfish schools crop filamentous turf algae across coupled outer reef spurs, preserving open rock for stony corals.",
            "Intensive night spear-fishing strips large grazing parrotfish from accessible inner reef sectors.",
            "Macroalgae smother ungrazed sectors before mobile boats and grazing fish pack nearby outer spurs cropped at algal-growth ceilings, flipping coral sections to algae.",
            "Algal overgrowth sweeps down barrier reef faces even as stony corals and coastal catches collapse.",
        ],
        "generic_stall": "Macroalgal overgrowth spreads relentlessly across barrier-reef spurs, displacing stony corals and degrading coastal marine biodiversity.",
        "remedies": {
            "stabilize": "Raise no-take reef sanctuary area across bordering spurs and enforce gear ceilings to defend healthy coral sectors from displaced fishing.",
            "backfire": "Close only the algal-choked sector and channel village spear boats onto healthy coral-rich neighboring spurs to hold catch totals level.",
            "mismatch": "Cut coastal sewage nitrogen runoff promptly to dampen self-fueling macroalgal nutrient growth across degraded nearshore coral reef flats and spurs.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Terraced Watershed Check-Dam Breach Sequence",
        "sentences": [
            "Every stepped hillside stone check-dam slows fierce monsoon torrents across terraced ravines, catching coarse gravel safely above valley orchards.",
            "Extreme cloudbursts burst uppermost masonry check-dams, releasing impounded mud, rock, and water down steep mountain gorges.",
            "Surging debris slams directly into brim-full lower terrace pools, by collapsing successive retaining walls down steep ravines onto valley farms.",
            "Towering mud-and-boulder surges roar out of canyon mouths, leaving valley irrigation canals buried deep in gravel.",
        ],
        "generic_stall": "Hillside erosion-control terraces lose stability swiftly during intense monsoon rain, raising severe debris-flow hazards for valley settlements.",
        "remedies": {
            "stabilize": "Carve lateral diversion chutes beside upper terraces and hold pre-monsoon reservoir drawdown ceilings to stop breach waves slamming lower check-dams.",
            "backfire": "Cut lateral bypass spillways from upper check-dams and retain brim-full terrace reservoirs to hold mountain monsoon breach runoff downstream.",
            "mismatch": "Anchor exposed upper gully walls with deep-rooted vetiver grass strips to interrupt self-fueling headcut scouring during intense monsoon mountain cloudbursts.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Estuarine Seagrass Herbivory Dugong Patch Shift",
        "sentences": [
            "Wide estuarine seagrass banks sustain heavier dugong and green-turtle grazing than narrow ribbons when leaf shoots grow freely.",
            "Port channel dredging smothers sheltered inner-bay seagrass shoals beneath thick opaque clay spoil across coastal basins.",
            "Displaced dugong herds move where bordering outer-shoal beds lie grazed close to shoot replacement, uprooting rhizomes until baywide meadows unravel.",
            "Seagrass cover collapses across coastal estuaries with emaciated megafauna and exposed eroding shorelines.",
        ],
        "generic_stall": "Seagrass meadow biomass and marine-grazer nutrition decline sharply across the coastal estuary following port construction.",
        "remedies": {
            "stabilize": "Place removable grazing-exclusion cages over stressed outer shoots and enforce boat-wake silt ceilings to defend healthy meadows from displaced grazing.",
            "backfire": "Haze dugongs out of dredged shipping slips into small outer-bay beds and allow continuous grazing across surviving coastal meadows.",
            "mismatch": "Halt port dredging turbidity plumes promptly to calm light-starvation and stop self-fueling sediment resuspension across inner bay seagrass shoals.",
        },
    },
]
