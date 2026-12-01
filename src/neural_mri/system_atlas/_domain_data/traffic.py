"""Traffic, Civil Infrastructure & Logistics (Discovery Domain 4) — 64 individually crafted native-mechanics cases."""

from __future__ import annotations

from typing import Any

DOMAIN_MENU: list[str] = [
    "Insert spacing intervals, speed harmonization limits, and holding gates to break self-amplifying headway bunching and queue surges.",
    "Meter vehicle entry rates and dock admissions so active lanes clear journeys instead of churning blocked merges.",
    "Adjust signal plans and fleet dispatch gradually using upstream flow sensors rather than sharp reactions to stale tallies.",
    "Audit end-to-end delivery integrity and passenger safety independently rather than rewarding narrow schedule or scan counts.",
    "Allocate per-carrier slot permits and peak corridor tolls across shared road, dock, and terminal infrastructure.",
    "Inspect hidden yard capacity and structural wear directly to stop steady net depletion while daily timetables look calm.",
    "Enforce strict intersection priority sequencing and timed berth preemption to clear mutually blocked vehicle and vessel movements.",
    "Contain disrupted hubs with hard diversion ceilings and phased service cutbacks so overflow stays off saturated neighbor routes.",
]

CASES: list[dict[str, Any]] = [
    # =========================================================================
    # A1_Autocatalytic_Runaway (8 cases; mismatch = A2)
    # =========================================================================
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "High-Frequency Urban Bus Corridor",
        "sentences": [
            "Articulated coaches travel down a busy downtown transit avenue on crisp five-minute headways across weekday morning commutes.",
            "A double-parked bakery delivery van detains one southbound coach beside midtown intersections for ninety seconds.",
            "Growing commuter crowds gather along upcoming curb shelters during that delay, dragging boarding longer at successive stops as an empty following coach overtakes it.",
            "Three articulated coaches soon roll nose to tail past shelters enduring fifteen-minute sidewalk waits.",
        ],
        "generic_stall": "Downtown arterial transit routes experience erratic arrival spacing and crowded curbside stops throughout morning commuter peaks.",
        "remedies": {
            "stabilize": "Hold early coaches briefly at mid-route timing stops using GPS spacing displays and allow full trailing buses to bypass sparse downtown curb shelters.",
            "backfire": "Instruct late coaches steadily at mid-route timing stops using GPS timetable displays and dispatch fresh trailing buses to chase crowded downtown curb shelters.",
            "mismatch": "Pace downtown coach departures from terminal bays using fixed signal entry gates and clear jammed cross-street turn pockets so active transit lanes flow.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Multi-Lane Freeway Phantom Brake Wave",
        "sentences": [
            "Suburban motorists cruise at sixty miles per hour across four busy interstate lanes during dry weekday morning commutes.",
            "One hurried sedan cuts across two lanes abruptly, forcing a pickup truck right behind it to jab its brakes.",
            "Close tailgaters press pedals harder to safeguard stopping room, sending a slower speed ripple backward across miles of packed interstate traffic.",
            "Vehicles miles upstream stop dead on dry open asphalt with no crash or obstacle anywhere ahead.",
        ],
        "generic_stall": "Interstate commuter lanes experience sudden speed drops and stop-and-go waves despite clear pavement and open lanes.",
        "remedies": {
            "stabilize": "Post variable overhead speed harmonization signs miles upstream and widen adaptive cruise spacing so minor brake taps fade across dense highway lanes.",
            "backfire": "Raise overhead expressway speed ceilings to seventy-five miles per hour and remove advisory slow-down gantries so dense commuter platoons pass interchanges rapidly.",
            "mismatch": "Activate metered entrance-ramp signals along suburban interchanges and space merge-lane entry timing so active highway lanes clear moving traffic smoothly.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Airport Departures De-Icing Apron Queue",
        "sentences": [
            "Winter ground crews coat departing jetliners with heated glycol across four dedicated airfield spray pads ahead of takeoff.",
            "Wet freezing sleet trims chemical holdover protection from thirty minutes down to fifteen across active airport ramps.",
            "Airliners queued behind slower booms lose valid ice protection mid-taxi and loop back into the spray queue, stretching turnaround waits for jets queued downstream.",
            "Recirculating airliners double spray pad queues inside an hour and freeze regional departures across the airfield.",
        ],
        "generic_stall": "Winter airfield departure aprons confront lengthened turnaround times and disrupted runway release intervals during freezing precipitation.",
        "remedies": {
            "stabilize": "Hold departing aircraft at terminal gates until spray bays clear and station mobile applicator trucks beside runway thresholds protecting glycol validity.",
            "backfire": "Release scheduled aircraft off terminal gates onto open taxiways rapidly and expand de-icing holding rings beside active booms speeding turnaround flows.",
            "mismatch": "Pace terminal pushback clearances to match runway departure counts and assign dedicated taxi corridors for delayed widebodies across busy apron lanes.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Container Port Reefer Chassis Pool",
        "sentences": [
            "Drayage trucking outfits haul chilled import boxes using wheeled steel frames staged beside coastal marine terminal piers.",
            "A customs portal outage slows outbound truck gate checks by two hours across busy morning arrivals.",
            "Wheeled frames sit trapped under waiting trailers inside export alleys, shrinking empty chassis returns to dockside cranes and stretching box unloading waits further.",
            "Crane aprons jam with unmounted chilled containers as regional pickup bookings pile across three days.",
        ],
        "generic_stall": "Marine container terminals experience mounting import gate delays and acute equipment shortages across refrigerated pickup lanes.",
        "remedies": {
            "stabilize": "Open off-dock wheeled chassis depots with firm detention tariffs and mount unloaded containers on frames once customs release clears across coastal piers.",
            "backfire": "Lengthen drayage return deadlines on rented chassis frames with open gate eligibility and mount arriving boxes straight on yard wheels across coastal piers.",
            "mismatch": "Schedule drayage gate bookings in firm two-hour arrival waves and clear half-loaded transfer aisles before admitting fresh regional truck convoys across piers.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Suburban Commuter Rail Platform Dwell",
        "sentences": [
            "Suburban commuter railcars run on crisp three-minute intervals carrying office workers into downtown terminal tracks.",
            "A faulty door relay detains one express consist at an inner suburban station for two minutes.",
            "Incoming travelers pack the next four platforms densely, dragging door closures longer and pushing the delayed train deeper off headway at successive stops.",
            "Following railcars bunch inside downtown tunnels as commuter arrivals slide twenty minutes past timetable.",
        ],
        "generic_stall": "Peak-hour commuter rail lines face prolonged station boarding delays and irregular train spacing across inner suburban stops.",
        "remedies": {
            "stabilize": "Station platform marshals beside busy doors using crisp closing chimes and run skip-stop intervals on late consists so trailing trains clear downtown stops.",
            "backfire": "Hold railcar doors open until waiting platform crowds squeeze aboard and run trailing consists tight behind late trains preserving posted suburban stops.",
            "mismatch": "Pace outer-branch junction merges inside five-minute dispatch slots and park empty deadhead railcars on rural sidings until central downtown platform tracks clear.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Automated Parcel Sortation Conveyor Loop",
        "sentences": [
            "Overhead optical scanners route twenty thousand overnight cardboard cartons hourly across tilted warehouse sortation loops.",
            "Crushed tape-wrapped cartons obscure barcode labels and trip diverter arms beside sort lane three.",
            "Rejected cartons ride return loops straight back onto crowded main belts, narrowing box spacing and causing optical cameras to misread clean labels too.",
            "Belt rejection ratios jump past sixty percent inside twelve minutes until safety interlocks stop sortation.",
        ],
        "generic_stall": "Overnight parcel sortation hubs suffer elevated scanner misreads and repeated conveyor interruptions during peak sorting windows.",
        "remedies": {
            "stabilize": "Route unreadable cartons into a manual keying spur upon one missed scan and install spacing gates ahead of primary warehouse camera bridges.",
            "backfire": "Raise main conveyor belt speed twenty percent and allow rejected cartons ten recirculation laps ahead of primary warehouse camera bridges.",
            "mismatch": "Match inbound trailer unloading pace to active chute speeds and route irregular polybags to side tables across busy overnight sorting hubs.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Cold-Chain Grocery Freezer Loading Dock",
        "sentences": [
            "Refrigerated food depots keep sub-zero staging rooms sealed behind inflatable rubber curtains during summer loading operations.",
            "A stalled pallet jack wedges one dock curtain partly open during humid afternoon rainstorms.",
            "Humid summer air frosts evaporator fins fast, lowering cooling airflow and warming the chamber so heavier vapor builds thicker ice across adjacent coils.",
            "Continuous defrost trips strip remaining refrigeration output until warehouse staff pull frozen pallets off the floor.",
        ],
        "generic_stall": "Refrigerated food warehouses confront rising staging-dock temperatures and degraded evaporator cooling performance during humid loading shifts.",
        "remedies": {
            "stabilize": "Install fast-closing air-curtain vestibules, shut breached bays promptly upon pallet stalls, and stagger coil defrost cycles during humid summer afternoons.",
            "backfire": "Open neighboring trailer bays together, expand manual hand-truck loading teams, and run evaporator fans at peak draw during humid summer afternoons.",
            "mismatch": "Space inbound freezer truck bookings into firm thirty-minute dock blocks and clear staged pallets off floors before opening fresh trailer doors.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "River Lock Approach Sediment Shoaling",
        "sentences": [
            "Inland grain barges glide cleanly through dredged concrete river locks maintained at twelve-foot minimum channel depths.",
            "Heavy spring floodwaters deposit a narrow gravel ridge across the lower lock entrance sill.",
            "Passing towboat propellers whip river silt into cross-currents around that bar, dropping fresh sandbanks that narrow draft and intensify wake scouring from subsequent tows.",
            "Usable channel clearance drops under nine feet inside weeks, stopping loaded grain barges along the river.",
        ],
        "generic_stall": "Inland river lock approaches experience rapid shoaling and restricted draft clearance across primary barge navigation lanes.",
        "remedies": {
            "stabilize": "Enforce idle-speed prop limits near lock sills, construct flow-training wing dikes, and deploy rapid spot dredging for initial gravel ridge buildup.",
            "backfire": "Instruct heavy towboats to push full-throttle engine bursts through shallow lock sills and deploy heavy prop wash for initial gravel ridge buildup.",
            "mismatch": "Pace upriver barge lockage bookings in coordinated single-direction fleets and hold empty tow runs during peak grain waves across lock approaches.",
        },
    },

    # =========================================================================
    # A2_Congestion_Thrashing (8 cases; mismatch = A3)
    # =========================================================================
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Container Yard Top-Pick Crane Stacking Blocks",
        "sentences": [
            "A port terminal stacks import steel containers three tiers high across paved yard blocks serving regional drayage gates.",
            "Customs delays pack yard stacks past ninety percent ahead of a double weekend vessel arrival.",
            "Retrieving a ground-row box compels gantry cranes to hoist, relocate, and restack four overlying boxes before loading one waiting drayage chassis.",
            "Crane operators spend entire days digging through buried stacks while finished truck gate pickups slide steeply.",
        ],
        "generic_stall": "Container terminal yard blocks report declining hourly truck gate productivity and prolonged crane retrieval cycles.",
        "remedies": {
            "stabilize": "Hold active yard stack density beneath seventy-five percent, rail surplus boxes inland, and confirm pickup slots ahead of grounding containers.",
            "backfire": "Raise active yard stacks five tiers high across open aisles, admit unscheduled trucks, and push gantry cranes reshuffling buried containers.",
            "mismatch": "Adjust monthly container storage rates in modest increments using forward vessel manifests so import pickups match yard room evenly.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Downtown Curbside On-Street Parking District",
        "sentences": [
            "Shoppers and local courier vans locate metered street stalls easily across a historic downtown commercial grid.",
            "A street festival closes two municipal parking decks while curbside meter tariffs stay cheaply frozen.",
            "Motorists circle narrow one-way blocks at five miles per hour hunting scarce curbs, trapping delivery vans behind crawling search lines at intersections.",
            "Cruising sedans account for nearly every slow downtown block as finished storefront visits drop sharply.",
        ],
        "generic_stall": "Historic commercial streets suffer chronic slow speeds and falling hourly storefront customer turnover across core blocks.",
        "remedies": {
            "stabilize": "Set dynamic curbside meter pricing to keep fifteen percent vacant street stalls and guide incoming drivers into peripheral shuttle garages.",
            "backfire": "Grant free two-hour downtown curbside parking across core blocks and convert corner loading zones into open street stalls for shoppers.",
            "mismatch": "Revise municipal garage parking rates in moderate seasonal increments using live stall occupancy probes so commuter arrivals spread cleanly.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Hub Airport Apron Gate-Hold Alleyway",
        "sentences": [
            "A regional airline hub cycles incoming and outgoing jets smoothly along twin-lane concourse alleys across daily banks.",
            "Line thunderstorms clear fast, sending thirty diverted jets toward one tight concourse inside twenty minutes.",
            "Landing airliners park inside taxi alleys blocking pushbacks at occupied gates, compelling ground crews to tow jets back and forth across cramped aprons to free one stand.",
            "Ramp tugs execute nonstop shuffling maneuvers while actual hourly runway departures fall well short of plan.",
        ],
        "generic_stall": "Hub airport terminal aprons experience severe departure delays and heavily congested aircraft ground movements after weather disruptions.",
        "remedies": {
            "stabilize": "Pace inbound approach arrivals to match vacant terminal gates and stage early jets on remote pads for clean outbound pushbacks.",
            "backfire": "Wave holding arrivals directly into concourse alleys upon landing and deploy double ramp-tug teams shuffling parked planes around occupied gates.",
            "mismatch": "Revise seasonal airline bank timetables in small monthly trims using forward weather forecasts so daily hub arrival banks stay balanced.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Freight Rail Classification Hump Yard",
        "sentences": [
            "Major railroads sort loose industrial railcars down gravity humps into forty outbound destination tracks cleanly.",
            "Peak autumn fertilizer and potash volumes pack ninety-five percent of classification tracks across one regional hub.",
            "Overflow strings spill across sorting switches, forcing yard locomotives to pull cuts backward, classify identical cars twice, and clear fouled leads.",
            "Switch engines tie up entire shifts cycling internal cuts while dispatched outbound freight trains lag daily targets.",
        ],
        "generic_stall": "Regional rail classification yards confront falling daily outbound train builds and heavily overworked yard switching crews.",
        "remedies": {
            "stabilize": "Hold inbound origin trains at upstream yards once track occupancy nears eighty percent and build solid single-destination blocks skipping intermediate humps.",
            "backfire": "Admit incoming branch trains straight into packed classification tracks and add switch locomotives pulling overflow cuts through intermediate humps nonstop.",
            "mismatch": "Update seasonal carload freight rates in moderate quarterly tiers using forward shipper bookings so industrial rail arrivals stay balanced.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Urban Emergency Department Ambulance Bay",
        "sentences": [
            "Trauma centers admit ambulance stretchers briskly, finish bedside diagnostics, and transfer stabilized patients upstairs into wards.",
            "Winter viral outbreaks pack inpatient rooms completely while incoming emergency ambulances climb week by week.",
            "Nurses check hallway stretchers again and again, draw fresh labs, and shuffle gurneys across cramped alcove bays keeping monitored patients visible.",
            "Clinical staff lose full workdays on corridor handoffs while finished patient discharges dip steeply.",
        ],
        "generic_stall": "Urban hospital emergency bays report prolonged ambulance offloading waits and declining completed clinical discharges per shift.",
        "remedies": {
            "stabilize": "Move ready discharges into lounge rooms early, guide minor walk-ins to urgent clinics, and pace active treatment bays for bedside clinical care.",
            "backfire": "Line double stretcher rows down emergency hallways, keep walk-in doors unrestricted, and mandate half-hour repeat triage checks for crowded hallway gurneys.",
            "mismatch": "Adjust seasonal hospital nurse-staffing rosters in gradual weekly steps using live clinic respiratory viral swabs so regional trauma ward staffing scales evenly.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Cross-Docking Less-Than-Truckload Freight Terminal",
        "sentences": [
            "A regional trucking terminal strips inbound trailers, sorts pallets across open floors, and loads outbound linehaul vans overnight.",
            "November retail shipments pack central staging lanes wall to wall ahead of midnight.",
            "Forklift drivers relocate blocking skids twice to reach buried destination doors as supervisors hunt misplaced crates and print fresh barcode labels.",
            "Dock workers log double pallet touches per bill while nightly dispatched linehaul trailers trail targets badly.",
        ],
        "generic_stall": "Regional less-than-truckload freight terminals suffer missed linehaul departures and soaring per-pallet warehouse handling hours.",
        "remedies": {
            "stabilize": "Hold surplus inbound trailers sealed in outer drop yards until central aisles stay thirty percent clear and load dense retail freight directly.",
            "backfire": "Strip arriving inbound trailers onto open dock floors upon gate entry and schedule overnight forklift teams restacking jammed staging aisles nonstop.",
            "mismatch": "Adjust regional weight surcharges in modest monthly steps using shipper purchase forecasts so terminal freight inflows track dock staffing smoothly.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Single-Lane Mountain Highway Work Zone",
        "sentences": [
            "Highway paving crews resurface narrow canyon roads by escorting alternating northbound and southbound convoys behind pilot pickups.",
            "Summer weekend campers crowd both canyon approaches past paved staging turnouts at once.",
            "Hurried sedans pull around orange cones onto narrow shoulders, trapping pilot trucks mid-canyon so flaggers stop both gates to back jammed vehicles out.",
            "Repeated manual clear-outs cut hourly canyon vehicle passages well below standard work-zone throughput.",
        ],
        "generic_stall": "Mountain highway repaving zones suffer frequent mid-canyon stoppages and plummeting hourly traffic passage counts.",
        "remedies": {
            "stabilize": "Install upstream metering checkpoints miles before canyon turnouts and set solid barriers along single-lane segments so escorted convoys clear smoothly.",
            "backfire": "Shorten pilot-car turnaround intervals to two minutes and wave backed-up campers around staging lanes so crowded mountain turnouts drain quickly.",
            "mismatch": "Schedule seasonal asphalt repaving budgets in steady multi-year increments using automated pavement sensors so canyon upkeep tracks road wear smoothly.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Inland Barge Grain Elevator Loading Pier",
        "sentences": [
            "A river elevator loads fifteen-barge export tows cleanly along a deep two-berth concrete river pier.",
            "Low autumn river stages crowd forty waiting export hulls inside the tight mooring fleet outside loading spouts.",
            "Harbor tugs consume whole schedules untying, shuffling, and mooring empty and partial barges out of narrow slips to reach scheduled hulls.",
            "Loading spouts hang silent during vessel maneuvers, cutting daily loaded export tonnage steeply.",
        ],
        "generic_stall": "Inland river grain piers experience steep declines in daily loaded grain tonnage despite full barge mooring fleets.",
        "remedies": {
            "stabilize": "Stage arriving empty barges at wide downstream fleeting zones and admit three ready hulls at once into the active elevator loading slip.",
            "backfire": "Moor arriving export tows tightly beside elevator piers and charter additional harbor switch boats shuffling nested hulls along active loading spouts.",
            "mismatch": "Update monthly barge demurrage tariffs in moderate increments using upstream river gauge projections so tow arrivals adjust smoothly across low water.",
        },
    },

    # =========================================================================
    # A3_Delayed_Oscillation (8 cases; mismatch = A4)
    # =========================================================================
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Navigation-App Detour Highway Routing",
        "sentences": [
            "Commuter mapping platforms distribute weekday drivers reliably across expressways and parallel suburban boulevards.",
            "A stalled moving van slows interstate lanes, though mobile speed feeds refresh six minutes behind live traffic.",
            "Apps steer thousands of motorists together onto one secondary boulevard, packing side streets solid as the freeway clears; stale speed maps pull crowds straight back.",
            "Expressway lanes jam for fifteen minutes as parallel boulevards sit open, flipping completely fifteen minutes on.",
        ],
        "generic_stall": "Metropolitan freeway and arterial corridors suffer alternating sudden traffic surges and unstable commuter travel times.",
        "remedies": {
            "stabilize": "Split recommended detours gradually across several arteries using predictive ramp-sensor readings so route guidance tracks live metropolitan corridor speeds.",
            "backfire": "Trigger aggressive single-route detours off thirty-second speed gaps using six-minute traffic summaries so commuters jump toward faster metropolitan corridors.",
            "mismatch": "Inspect end-to-end trip arrival accuracy and neighborhood crash records through third-party monitors so routing rewards safe travel over app clicks.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Regional Trucking Spot-Freight Dispatch Board",
        "sentences": [
            "Owner-operator fleets position dry-van tractors across manufacturing corridors whenever broker load boards reflect stable plant schedules.",
            "Weekly freight newsletters print Midwest truck shortages five days past seasonal appliance shipping highs.",
            "Fleets deadhead hundreds of rigs into Chicago together, sinking outbound spot bids overnight and driving mass unladen exits that leave regional shippers stranded soon on.",
            "Midwest docks see rows of parked tractors one Monday and heavy uncollected freight stacks a fortnight on.",
        ],
        "generic_stall": "Regional dry-van trucking corridors suffer recurring weekly whiplash in available tractors and freight pickup reliability.",
        "remedies": {
            "stabilize": "Publish live warehouse dock booking calendars for carriers and revise lane premiums in modest steps so tractor supply matches plant schedules.",
            "backfire": "Post large daily surge bounties off weekly broker rate sheets and shift whole regional fleets straight into top freight spot lanes.",
            "mismatch": "Inspect undamaged on-time pallet deliveries through receiving dock staff so dispatch pay rewards freight integrity over weekly loaded miles.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Adaptive Urban Traffic Signal Corridor",
        "sentences": [
            "An automated arterial controller coordinates north-south and cross-street green phases across twenty suburban intersections cleanly.",
            "Roadway induction loops send vehicle volume counts to central servers in delayed fifteen-minute reporting blocks.",
            "Software stretches north-south greens sharply past a commuter wave, piling long east-west lines prior to flipping splits sharply and stranding north-south cars.",
            "Northbound corridors clear completely as cross-streets back up blocks deep, reversing direction sharply on subsequent cycles.",
        ],
        "generic_stall": "Suburban signalized intersections experience erratic queue buildups and shifting directional delays throughout evening rush hours.",
        "remedies": {
            "stabilize": "Adjust arterial green splits by five seconds per cycle using live upstream radar readings so perpendicular suburban intersections adapt smoothly through evening commutes.",
            "backfire": "Adjust arterial green splits by forty seconds per cycle using fifteen-minute loop volume summaries so perpendicular suburban intersections react forcefully through evening commutes.",
            "mismatch": "Track door-to-door corridor bus travel times and pedestrian crossing safety via field observers so signal tuning rewards real mobility over vehicle tallies.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "City Bike-Share Van Rebalancing Fleet",
        "sentences": [
            "Municipal box vans move rental bicycles from hilltop neighborhoods down to riverfront offices for daily commutes.",
            "Central dispatch logs trail live morning commuter dock checkouts by ninety minutes.",
            "Vans strip bicycles off residential hills right as late-morning riders walk outside, packing downtown docks prior to racing uphill once commuters already left.",
            "Hilltop racks stand depleted during morning rushes and overflow with locked bicycles two hours on.",
        ],
        "generic_stall": "Urban bike-share networks suffer alternating full-dock lockouts and bare neighborhood racks throughout weekday commutes.",
        "remedies": {
            "stabilize": "Dispatch smaller frequent van transfers guided by live checkout velocity and rail arrival timetables so neighborhood docks hold balanced bike stock.",
            "backfire": "Double van rebalancing batch loads and trigger full-station sweeps off ninety-minute dock utilization sheets whenever urban stations reach extreme levels.",
            "mismatch": "Inspect bicycle brake wear and finished rider trips independently so contractor pay rewards usable fleet quality over daily van transfers.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Regional Supermarket Cold-Snap Distribution",
        "sentences": [
            "Regional food wholesalers schedule grocery truckloads against ordinary neighborhood supermarket checkouts.",
            "Manual store inventory tallies lag sudden winter storm pantry buying by two full weeks across rural counties.",
            "Buyers book huge emergency replenishment loads arriving in warm sunshine, triggering harsh order cuts that strip shelves ahead of fresh winter freezes.",
            "Warehouse coolers spoil with surplus milk in mild weeks and leave retail staples racks depleted when frost returns.",
        ],
        "generic_stall": "Regional grocery distribution centers experience recurring swings between warehouse overstock spoilage and empty retail shelves.",
        "remedies": {
            "stabilize": "Feed nightly supermarket register scans directly to regional buyers and hold weekly order revisions inside moderate bands for balanced store stock.",
            "backfire": "Triple rush vendor deliveries off biweekly store shortage reports and halt replenishment orders completely once regional warehouse coolers fill up.",
            "mismatch": "Audit fresh-produce shelf life and retail spoilage ratios independently so buyer incentives reward durable food quality over gross cases shipped.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Maritime Empty Container Repositioning Loop",
        "sentences": [
            "Global liner alliances reposition unladen steel boxes routinely from European import piers back to Asian export factories.",
            "Six-week ocean transits place returning box arrivals far behind shifting seasonal factory shipping waves.",
            "Carriers charter massive emergency sweeper ships during severe Asian shortages, landing stacks of unused boxes during factory holidays and cancelling voyages ahead of spring exports.",
            "Export factories face severe box scarcity one spring and overflowing unused stacks blocking port gates two quarters on.",
        ],
        "generic_stall": "International container shipping lines confront recurring multi-month swings between empty container gluts and severe exporter shortages.",
        "remedies": {
            "stabilize": "Link empty-box sailing calendars to confirmed ninety-day factory export bookings and phase charter changes gradually so box supply tracks cargo demand.",
            "backfire": "Charter rush empty-repositioning ships off low Asian depot tallies and cancel westbound empty sailings completely once yard stacks build up.",
            "mismatch": "Inspect steel box floor integrity and factory stuffing turnarounds independently so equipment teams earn rewards on usable containers over raw moves.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Airport Ride-Hailing Staging-Lot Surge Pricing",
        "sentences": [
            "App-based car drivers serve airport arrival curbs routinely out of a three-hundred-stall lot beside terminal roadways.",
            "Ten-minute pickup heatmaps trail sudden evening widebody landing waves across busy concourses.",
            "High surge multipliers draw hundreds of cars off city avenues once arriving travelers already grabbed cabs, sinking fares to base levels and clearing the lot ahead of incoming landings.",
            "Curbside pickup lanes stand deserted with long traveler queues at eight o'clock and pack with parked cars twenty minutes on.",
        ],
        "generic_stall": "Airport ride-hailing pickup curbs experience jarring swings between severe driver shortages and gridlocked staging lots.",
        "remedies": {
            "stabilize": "Tie driver staging incentives to live radar flight-landing schedules and adjust surge bonuses in gradual tiers so car supply matches arriving jets.",
            "backfire": "Spike automatic fare multipliers sharply off ten-minute pickup wait logs and drop rates straight to baseline once staging lots fill up.",
            "mismatch": "Audit curbside pickup safety and completed passenger ride ratings via airport staff so dispatch rules reward trip quality over fast app matches.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "County Road-Salt Snowplow Dispatch Center",
        "sentences": [
            "A county highway depot pre-treats ridge arterials and runs salt plows across ordinary winter storms.",
            "Hilltop weather gauges transmit pavement temperature readings hourly instead of live across fast cold fronts.",
            "Supervisors launch full plow brigades heavily past brief squalls, recalling trucks off wet asphalt right prior to evening refreezing across shaded hill roads.",
            "County lanes sit dry and crusted in excess salt mid-afternoon, yet glaze into untreated ice during evening commutes.",
        ],
        "generic_stall": "County winter highway operations struggle with poorly timed plow deployments and hazardous refreezing along rural commuter corridors.",
        "remedies": {
            "stabilize": "Deploy live embedded pavement frost probes and stagger continuous light brining patrols ahead of freezing fronts for consistent winter road grip.",
            "backfire": "Launch the full county plow brigade at heavy salt spread off hourly storm summaries and recall trucks to barns once snow stops.",
            "mismatch": "Audit post-storm roadway friction and winter crash records via state police logs so depot budgets reward safe travel over salt tonnage.",
        },
    },

    # =========================================================================
    # A4_Proxy_Metric_Gaming (8 cases; mismatch = A5)
    # =========================================================================
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Commercial Airline On-Time Pushback Scorecard",
        "sentences": [
            "Hub airlines coordinate boarding bridges, baggage carts, and pushback tugs to deliver connecting travelers reliably.",
            "Federal scorecards and leadership incentives reward airline stations for shutting aircraft doors within fourteen minutes of schedule.",
            "Gate agents close boarding doors ahead of connecting travelers sprinting down halls and leave transfer luggage carts sitting on tarmac ramps.",
            "Published on-time departure numbers rise to industry records; missed passenger connections and lost-baggage disputes soar across hub flights.",
        ],
        "generic_stall": "Domestic hub airlines confront soaring missed passenger connections and rising misdirected baggage claims across connecting flights.",
        "remedies": {
            "stabilize": "Grade airline station directors on verified passenger arrival completion and external transferred-bag reviews across connecting domestic hub departures.",
            "backfire": "Grade airline station directors on strict fourteen-minute cabin-door closures and automated late-pushback reprimands across connecting domestic hub departures.",
            "mismatch": "Assign explicit per-carrier hourly gate slots and peak taxiway access fees so competing hub flights preserve shared concourse ramp room.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Parcel Delivery Route Stop-Completion Quota",
        "sentences": [
            "Last-mile courier stations dispatch neighborhood delivery vans to place insured retail consumer packages securely by residential front porches.",
            "Regional supervisors award daily courier stipends for scanning two hundred completed residential route stops ahead of dusk.",
            "Drivers drop boxes exposed beside apartment lobbies or mark distant rural driveways undeliverable without stepping out of vans.",
            "Scanned daily stop numbers surpass district benchmarks handily; stolen-parcel disputes and next-day redelivery expenses rise steeply across suburbs.",
        ],
        "generic_stall": "Last-mile parcel delivery stations report climbing redelivery expenses and mounting customer theft complaints across suburban routes.",
        "remedies": {
            "stabilize": "Link courier stipends to photo-confirmed household receipt and random neighborhood delivery reviews while dropping daily stop-scan targets across delivery depots.",
            "backfire": "Link courier stipends to two hundred thirty daily stop scans and automated hourly scanner pace alerts while raising route targets across delivery depots.",
            "mismatch": "Assign dedicated delivery-van curb permits and timed loading-zone allocations per district so competing couriers preserve downtown commercial street access.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Municipal Bus Route Checkpoint Adherence Bonus",
        "sentences": [
            "Contracted city transit carriers run neighborhood bus routes linking outer residential avenues with downtown office job corridors.",
            "Transit contracts disburse monthly incentive checks whenever coaches cross mid-route radio timing checkpoints inside sixty seconds of posted timetables.",
            "Delayed operators pass crowded curb stops holding waiting riders or turn coaches short mid-route to cross checkpoint clocks on time.",
            "Contractual checkpoint punctuality tops ninety-seven percent; stranded outer-avenue commuters abandon urban bus routes across residential neighborhoods.",
        ],
        "generic_stall": "Contracted municipal bus lines suffer steep ridership losses and rising commuter complaints about unreliable neighborhood service.",
        "remedies": {
            "stabilize": "Score transit contractors off actual rider wait durations from farebox boarding logs and mystery-rider sampling across urban bus corridors.",
            "backfire": "Double contract fines for late radio checkpoint pings and enforce stricter mid-route timetable deductions across metropolitan urban bus corridors.",
            "mismatch": "Enforce dedicated per-route terminal bay permits and peak transit-lane access caps so overlapping express buses preserve downtown curb room.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "State Highway Bridge Inspection Count Target",
        "sentences": [
            "State highway districts send structural engineers to inspect steel bearings, concrete piers, and deck joints across county spans.",
            "Legislative oversight panels score district offices off total bridges marked inspected per field engineer.",
            "Stretched engineers perform rapid windshield drive-bys and copy prior sheets rather than rigging snooper trucks to probe underside girder rust.",
            "Bridge inspection completion dashboards reach one hundred percent; hidden steel gusset cracks soon force emergency span barricades.",
        ],
        "generic_stall": "State highway agencies confront unexpected structural bridge closures despite consistently high annual inspection completion tallies.",
        "remedies": {
            "stabilize": "Mandate third-party spot re-inspections with ultrasonic thickness logs and score highway offices on remediated structural defects across county spans.",
            "backfire": "Mandate higher weekly bridge-inspection targets per field engineer and trim multi-day hands-on rigging budgets across rural county spans.",
            "mismatch": "Require permit-based overweight freight routing and per-axle bridge tolls so heavy haulers preserve rural highway structural span life.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Container Terminal Crane Lifts-Per-Hour Lease",
        "sentences": [
            "Deepwater port terminals unload chilled fruit reefers and factory machinery alongside empty steel boxes off arriving ships.",
            "Port authority leases award fee rebates for exceeding thirty-five gross crane lifts per working hour.",
            "Yard planners hoist light empty boxes along easy outer vessel rows first while leaving priority refrigerated produce buried inside lower holds.",
            "Hourly crane-lift totals set port records; perishable grocery cargoes miss inland cold-chain rail departures.",
        ],
        "generic_stall": "Deepwater port terminals report worsening perishable cargo delays and missed inland rail connections despite busy crane shifts.",
        "remedies": {
            "stabilize": "Tie port lease rebates to priority-cargo gate release speeds and external importer service reviews across deepwater coastal container wharves.",
            "backfire": "Tie port lease rebates to forty hourly crane moves and live operator lift leaderboards across deepwater coastal container wharves.",
            "mismatch": "Allocate binding per-carrier berth time windows and escalating yard dwell fees so large ocean alliances preserve common crane throughput.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Municipal Ambulance Eight-Minute Response Contract",
        "sentences": [
            "Private medical transport fleets run advanced life-support ambulances across urban neighborhoods under franchise deals.",
            "Franchise rules fine carriers heavily whenever a first responder crosses eight minutes past emergency alarm.",
            "Operators stage fast solo supervisor SUVs lacking stretchers at dense junctions to stop response clocks as transport rigs roll slowly from distant garages.",
            "Recorded first-arrival averages improve sharply; actual trauma-patient hospital arrival intervals stretch longer across outer wards.",
        ],
        "generic_stall": "Metropolitan emergency medical systems report longer trauma transport intervals and worsening patient stabilization times across outer wards.",
        "remedies": {
            "stabilize": "Review total call-to-emergency-room transport intervals and clinical patient survival records externally across metropolitan emergency medical transport franchise zones.",
            "backfire": "Tighten franchise response-time penalties to six minutes flat and deduct monthly carrier stipends across metropolitan emergency medical franchise zones.",
            "mismatch": "Assign dedicated non-urgent clinic transfer quotas and peak dispatch user charges so routine shuttles preserve urban emergency ambulances.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Freight Rail Terminal Dwell-Time Scorecard",
        "sentences": [
            "Regional railroad divisions assemble mixed industrial freight trains inside classification yards for scheduled deliveries to factory rail sidings.",
            "Corporate leaders grade local yardmasters around minimizing average hours each freight railcar sits inside fenced terminal tracks.",
            "Local supervisors shove half-built trains out onto unserviced rural sidings past yard-limit signs to freeze electronic dwell timers.",
            "Published terminal dwell averages hit historic lows; customer dock-to-dock rail delivery durations lengthen badly across industrial accounts.",
        ],
        "generic_stall": "Regional freight railroads face lengthening customer transit times and growing shipper complaints over stranded industrial railcars.",
        "remedies": {
            "stabilize": "Evaluate terminal supervisors on end-to-end shipper door delivery reliability and rural siding storage reviews across regional freight networks.",
            "backfire": "Evaluate terminal supervisors on twelve-hour maximum yard dwell ceilings and rapid railcar departure timestamps across regional freight rail networks.",
            "mismatch": "Assign binding mainline trackage slot reservations and per-train corridor fees so rival freight divisions preserve shared regional rail tracks.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Municipal Pothole Work-Order Closure Metric",
        "sentences": [
            "Street maintenance teams saw-cut broken winter asphalt, dry gravel bases, and roll hot-mix patches ahead of spring rains.",
            "Mayoral performance reviews judge road-repair wards off total pothole work orders marked closed weekly.",
            "Foremen instruct staff to dump loose cold-patch mix into wet craters without squaring edges or compacting asphalt, closing dozens of tickets before lunch.",
            "Weekly closed work-order totals double fast; passing tires kick gravel loose and identical potholes reopen two weeks afterward.",
        ],
        "generic_stall": "Municipal arterial roads suffer rapidly recurring pavement failures and rising driver suspension-damage claims across city wards.",
        "remedies": {
            "stabilize": "Inspect repaired pavement ninety days post-patch via third-party engineering probes and reward road wards for twelve-month asphalt patch survival.",
            "backfire": "Enforce steeper weekly closed work-order minimums per paving squad and reward road wards for higher daily ticket clearance totals.",
            "mismatch": "Require per-project utility trenching permits and escalating lane-closure fees so competing telecom contractors preserve shared municipal city asphalt.",
        },
    },

    # =========================================================================
    # A5_Commons_Depletion (8 cases; mismatch = A6)
    # =========================================================================
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Unpriced Urban Curbside Delivery Loading Zone",
        "sentences": [
            "Parcel couriers, kitchen suppliers, and plumbing vans unload beside busy storefronts using unpriced downtown curb blocks.",
            "Rising online retail volume brings dozens of commercial fleets into unmetered curb strips each morning.",
            "Drivers park box vans for three hours sorting cartons instead of paying garage fees, wiping out quick drop spaces and pushing late trucks into travel lanes.",
            "Double-parked vans choke downtown avenues, slowing transit coaches and commercial couriers district-wide.",
        ],
        "generic_stall": "Commercial retail avenues suffer pervasive double-parking, obstructed transit lanes, and slow curbside freight unloading.",
        "remedies": {
            "stabilize": "Assign app-booked fifteen-minute commercial curb permits with steep overtime fees per courier fleet across downtown retail curb strips.",
            "backfire": "Convert neighboring downtown transit stops into unpriced loading bays with generous dwell limits per courier fleet across downtown retail curb strips.",
            "mismatch": "Inspect subsurface curb drainage and pavement slab wear directly each spring while tidy sweeping grades conceal sidewalk base decay.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Harbor Outer Anchorage and Pilot-Boat Pool",
        "sentences": [
            "Ocean container lines drop anchor across a coastal estuary served by twelve harbor pilot launches.",
            "Tight retail store deadlines make unreserved berth queueing lucrative across Pacific shipping routes.",
            "Captains burn heavy bunker oil sprinting to claim outer-bay anchor circles ahead of rivals, crowding safety anchor zones tightly and stretching pilot launches thin.",
            "Packed anchorages raise hull collision hazards and delay harbor pilot boarding across vessels calling at port.",
        ],
        "generic_stall": "Coastal port approaches suffer overcrowded outer anchorages, delayed harbor pilot boarding, and elevated vessel navigation risks.",
        "remedies": {
            "stabilize": "Issue booked berth-slot appointments weeks offshore paired with graduated anchorage usage fees across ships entering the busy coastal estuary.",
            "backfire": "Dredge ten additional unreserved anchor circles offshore paired with free unscheduled entry across ships entering the busy coastal estuary.",
            "mismatch": "Measure outer-bar channel shoaling directly monthly and fund preventative dredging early while routine vessel timetables mask thinning under-keel depth.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Exempt-Vehicle Freeway High-Occupancy Lane",
        "sentences": [
            "Regional highway planners reserve a concrete express lane down a packed commuter freeway for carpools and transit coaches.",
            "State legislators issue free solo-driver decals to hybrid sedans and clean-fuel fleets with no aggregate decal ceiling.",
            "Solo motorists adopt exempt stickers rapidly to bypass stalled general lanes, packing the reserved strip until express speeds match main-lane crawl.",
            "Express buses lose fifteen minutes per trip, depriving carpoolers and transit riders of reliable highway speeds.",
        ],
        "generic_stall": "Metropolitan freeway express lanes suffer degraded travel speeds and declining commuter bus schedule reliability.",
        "remedies": {
            "stabilize": "Retire blanket solo-driver exemptions, price single-occupant entry via dynamic congestion tolls, and guarantee express coaches steady metropolitan highway speeds.",
            "backfire": "Pave the highway shoulder into a partial access lane, preserve blanket solo-driver exemptions, and pull extra hybrid commuters into express lanes.",
            "mismatch": "Inspect bridge-deck steel fatigue directly beneath express lanes and schedule preventive sealing while smooth ride-quality metrics conceal internal wear.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Municipal Stormwater Sewer Retention Network",
        "sentences": [
            "Historic riverside neighborhoods drain summer rainfall safely through a brick trunk sewer laid decades ago under downtown streets.",
            "Expanding suburban shopping plazas pave hundreds of upstream acres lacking underground runoff retention vaults.",
            "Builders trim site-grading expenses by piping lot runoff straight into public street drains, swamping lower trunk pipes during moderate summer storms.",
            "Intersections flood knee-deep across downstream residential blocks while backed-up culverts soak warehouse basements.",
        ],
        "generic_stall": "Lower-basin urban neighborhoods confront frequent street flooding and overwhelmed municipal drainage culverts during moderate rainfall.",
        "remedies": {
            "stabilize": "Enforce parcel-level impervious runoff quotas with graduated stormwater utility fees so upstream retail plazas build on-site retention vaults.",
            "backfire": "Widen two downstream street grates modestly with unrestricted commercial drainage hookups so upstream retail plazas pipe rainwater downstream.",
            "mismatch": "Inspect internal trunk-sewer brick mortar erosion via camera crawlers and patch persistent seepage while dry-weather flow gauges stay normal.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Unscheduled Freight Rail River Bridge Trackage",
        "sentences": [
            "Three freight railroads and a commuter agency cross a single-track steel river span under shared trackage rights.",
            "Rising intermodal trade leads railroad dispatchers to launch loaded trains immediately once local yards finish assembly.",
            "Uncoordinated trains converge on bridge approaches together, packing passing sidings and stalling opposing consists for hours outside bridge signals.",
            "Corridor arrival reliability fails across every rail operator despite light daily bridge tonnage.",
        ],
        "generic_stall": "Shared regional rail river crossings experience chronic approach queues and unpredictable multi-operator corridor transit times.",
        "remedies": {
            "stabilize": "Establish a unified bridge dispatch schedule assigning per-carrier crossing slots with peak-window user tolls across the steel river span.",
            "backfire": "Construct an unreserved holding track beside the western abutment with unrestricted unscheduled bridge access across the steel river span.",
            "mismatch": "Monitor bridge-pier scour depth and bearing pin fatigue continuously and fund structural retrofits while routine train speeds stay normal.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Unweighed Rural County Quarry Haul Road",
        "sentences": [
            "A two-lane county farm-to-market highway carries milk tankers, grain wagons, and postal vans across rolling hills.",
            "Fresh gravel quarries appear beside the western ridge where county roads lack roadside axle-weight scales.",
            "Quarry and timber haulers overload dump trailers past design ratings to trim per-ton transport bills, cracking asphalt far faster than county paving repairs.",
            "Deep wheel ruts and crumbling shoulders slow rural ambulances and isolate farming towns.",
        ],
        "generic_stall": "Rural county highways suffer rapid asphalt breakup, unsafe shoulder erosion, and rising vehicle repair costs for local traffic.",
        "remedies": {
            "stabilize": "Install automated weigh-in-motion axle scales and levy per-ton overweight haulage permits on quarry fleets across rural county farm highways.",
            "backfire": "Lay a thin coat of unreinforced surface asphalt and preserve unrestricted trailer weights on quarry fleets across rural county farm highways.",
            "mismatch": "Measure subsurface clay roadbed moisture directly quarterly and rebuild clogged drainage ditches while fresh surface striping hides base settling.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Port Cold-Storage Customs Inspection Apron",
        "sentences": [
            "Produce importers use a dockside customs apron fitted with sixty chilled wall outlets during perishable inspections.",
            "Winter berry harvests bring twenty brokerage firms onto the unpriced customs staging apron.",
            "Early brokers plug reefers in overnight for cheap cold storage awaiting customs stamps, occupying wall outlets and leaving arriving trucks baking in sunny lots.",
            "Chilled fruit spoils inside uncooled waiting trailers across brokerage firms using the port.",
        ],
        "generic_stall": "Port produce inspection aprons report severe refrigerated power-plug shortages and rising perishable spoilage during seasonal peaks.",
        "remedies": {
            "stabilize": "Assign broker-specific four-hour outlet reservations paired with steep hourly overstay fees across the dockside produce customs inspection apron.",
            "backfire": "Install ten additional unpriced wall outlets paired with generous overnight plug eligibility across the dockside produce customs inspection apron.",
            "mismatch": "Track substation transformer oil heat directly and upgrade aging dock wiring while normal voltage gauges obscure steady insulation wear.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Unslotted Metropolitan General-Aviation Approach Sector",
        "sentences": [
            "Commuter airliners use busy metropolitan approach airspace alongside corporate charter jets and weekend flight-school planes.",
            "Sunny Friday afternoons draw dozens of unscheduled recreational flights into the terminal corridor at zero reservation cost.",
            "Uncoordinated flights cluster down final glide paths beside scheduled jets, packing radar scopes and pushing airliners and charters into airborne holding loops.",
            "Airborne holding delays exceed forty minutes across aircraft serving the metropolitan basin.",
        ],
        "generic_stall": "Metropolitan approach airspace experiences recurring Friday afternoon holding patterns and delayed landings across commercial and private flights.",
        "remedies": {
            "stabilize": "Mandate advance arrival slot reservations with peak-hour airspace user fees across general-aviation operators entering busy metropolitan approach sectors.",
            "backfire": "Expand outer airborne holding-pattern rings modestly with unscheduled approach clearances across general-aviation operators entering busy metropolitan approach sectors.",
            "mismatch": "Audit radar console maintenance logs directly and replace aging approach transmitters across towers while clear-weather arrival rates remain steady.",
        },
    },

    # =========================================================================
    # A6_Buffer_Cliff_Collapse (8 cases; mismatch = A7)
    # =========================================================================
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Freight Railroad Locomotive Reserve Roster",
        "sentences": [
            "Freight railroads hold forty freshly overhauled standby diesel locomotives covering routine mechanical failures.",
            "Strong container volumes persuade operating officers to postpone heavy engine overhauls and pull standby units onto mainlines continuously.",
            "Train departure boards show punctual times across three quarters; sidelined broken locomotives pile inside repair shops faster than mechanics rebuild them.",
            "Once the last operable standby unit rolls out in October, minor breakdowns cancel twenty percent of network trains abruptly.",
        ],
        "generic_stall": "Freight railroad networks confront sudden widespread locomotive shortages and abrupt mainline train cancellations.",
        "remedies": {
            "stabilize": "Track operable standby-roster counts openly, fund heavy shop rebuilds early, and trim train starts while spare locomotive pools remain substantial.",
            "backfire": "Publish peak-season train boards openly, silence low-tier shop warnings early, and run maximum timetables while daily departures remain punctual.",
            "mismatch": "Enforce strict passing-siding priority rules across opposing corridor consists and preempt stalled locals so locked mainline tracks release promptly.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Coastal Highway Steel Truss Corrosion Margin",
        "sentences": [
            "Coastal highway spans carry thirty thousand commuters across saltwater bays on thick original steel flange girders.",
            "Tight county budgets push officials to skip salt-washing and protective repainting across twelve fiscal budgets.",
            "Commuters roll across four smooth lanes free of potholes or closures; marine salt thins load-bearing steel flanges under blistered paint.",
            "Ultrasonic probes expose section loss past engineering minimums, forcing state troopers to barricade the bay bridge prior to evening rush.",
        ],
        "generic_stall": "Coastal highway corridors confront abrupt emergency bridge closures and severe regional commuter detours.",
        "remedies": {
            "stabilize": "Log yearly ultrasonic flange-thickness readings directly and fund continuous blast-and-coat programs well before steel thickness nears load limits.",
            "backfire": "Retain unrestricted four-lane bridge openings routinely and stretch structural repainting budgets well beyond inspection dates while deck surfaces look intact.",
            "mismatch": "Sequence bridge drawspan lifts and toll-plaza approach priorities strictly so mutually blocking river barges and commuter lines clear promptly.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Municipal Drinking-Water Reservoir Storage Headroom",
        "sentences": [
            "Growing desert cities supply municipal taps from deep canyon reservoirs holding four years of urban water demand.",
            "New housing tracts push urban pumping persistently past average watershed snowmelt inflows across five dry winters.",
            "Kitchen taps flow at normal line pressure and parks remain green; submerged deep storage drops steadily down steep canyon walls.",
            "Reservoir elevation hits intake dead-pool mid-summer, forcing engineers to shut commercial cooling towers and declare sudden rationing.",
        ],
        "generic_stall": "Metropolitan municipal water systems confront abrupt emergency rationing and threatened commercial supply continuity.",
        "remedies": {
            "stabilize": "Publish net watershed inflow deficits openly and enact graduated water conservation pricing with permit offsets while deep canyon storage stays ample.",
            "backfire": "Hold municipal residential water bills flat openly and approve new landscape watering permits while household tap pressure stays normal.",
            "mismatch": "Enforce ordered valve-maintenance shutdown lists across interconnected urban municipal water pumping districts so mutually blocked delivery mains restore normal flow promptly.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Ocean Liner Spare-Vessel Schedule Margin",
        "sentences": [
            "Trans-Pacific liner loops operate ten container vessels holding built-in sea-speed reserve for weather delays.",
            "Elevated freight rates persuade route planners to pull one hull off the string and add two coastal port calls.",
            "Captains steam at peak throttle continuously; published port arrival schedules show punctual dates while overhaul windows and harbor recovery slack disappear.",
            "Remaining speed slack runs out during winter gales, forcing blanked voyages and skipped port calls across the string.",
        ],
        "generic_stall": "Trans-Pacific container liner strings suffer sudden blanked sailings and skipped weekly port calls across coastal terminals.",
        "remedies": {
            "stabilize": "Measure sea-speed slack and engine overhaul hours directly, returning a tenth vessel early when harbor dwell erodes schedule recovery.",
            "backfire": "Retain the tight nine-vessel sailing calendar directly and widen port-delay warning bands early when published arrival schedules hold punctual.",
            "mismatch": "Enforce strict berth-clearance priority between arriving feeder ships and departing mother vessels so mutually held port channels clear swiftly.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Airport Runway Snow-Disposal Melt-Pit Capacity",
        "sentences": [
            "Northern hub airfields haul plowed runway snow into underground concrete melt pits warmed by natural-gas burners.",
            "Three back-to-back lake-effect blizzards dump wet slush into the pit twice as fast as submerged burners liquefy it.",
            "Active runways remain black and clear for forty-eight hours; unmelted icy slush rises inside the dark concrete vault toward surface grates.",
            "The pit brims over mid-blizzard on day three, stopping runway plow trucks and shutting the airfield instantly.",
        ],
        "generic_stall": "Northern hub airports experience abrupt mid-storm runway closures despite steady early snow-removal operations.",
        "remedies": {
            "stabilize": "Install continuous vault-depth probes inside thermal melt pits and open off-runway snow dumps early when slush inflow passes burner rates.",
            "backfire": "Route runway dump trucks exclusively into primary thermal melt pits and mute mid-vault slush alerts early when runway pavement stays bare.",
            "mismatch": "Enforce strict ordered runway-crossing priority rules between winter plow convoys and taxiing airliners so mutually held airfield taxiway intersections clear promptly.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Regional Trucking Fleet Tire-Tread Margin",
        "sentences": [
            "Midwest grocery fleets service four hundred refrigerated trailers under mileage-based tire replacement calendars.",
            "Quarterly cost targets persuade fleet executives to stretch trailer tire-replacement intervals by thirty thousand highway miles.",
            "Store deliveries arrive on clockwork timetables across fourteen months; rubber tread wears thin across nearly every trailer axle together.",
            "Autumn rains ignite waves of roadside blowouts and state safety inspections sidelining one-third of trailers inside a week.",
        ],
        "generic_stall": "Regional refrigerated trucking fleets suffer sudden waves of roadside breakdowns and widespread state safety out-of-service orders.",
        "remedies": {
            "stabilize": "Scan trailer tread depth directly at yard drive-over gauges and restore staggered tire replacements well before rubber nears wear floors.",
            "backfire": "Retain stretched tire-mileage replacement policies directly to protect quarterly budgets and defer yard tread reviews while store deliveries run smoothly.",
            "mismatch": "Enforce ordered drop-yard trailer spotting priorities between inbound linehaul tractors and yard hostlers so mutually blocked dock doors release cleanly.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Port Ship-Channel Under-Keel Clearance Margin",
        "sentences": [
            "Estuarine deepwater container ports depend on authorized forty-five-foot navigation channels dredged routinely against incoming river silt deposits.",
            "Federal budget stalemates postpone hopper-dredge maintenance contracts across four consecutive rainy spring mountain snowmelts.",
            "Deep-draft container vessels dock on schedule year after year; river silt raises the outer bar and trims under-keel clearance inch by inch.",
            "A low spring tide strips remaining water depth abruptly, stranding six loaded container ships outside harbor buoys.",
        ],
        "generic_stall": "Estuarine container ports face abrupt vessel grounding hazards and sudden outer-bar transit bans for deep-draft ships.",
        "remedies": {
            "stabilize": "Run monthly multibeam sonar depth surveys across outer bars and trigger maintenance dredging contracts early when siltation trims authorized depth.",
            "backfire": "Clear deep-draft vessel transits off standard tidal tables and postpone sonar channel surveys early when pilots report uneventful harbor crossings.",
            "mismatch": "Sequence inbound deep-draft container ships and outbound chemical tankers under single-channel priority rules so mutually held harbor vessels clear port cleanly.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Subway Traction-Power Substation Spare Rectifiers",
        "sentences": [
            "Metropolitan subways energize rush-hour trains through legacy traction substations outfitted with generous redundant rectifier banks.",
            "Across a decade transit planners buy longer ten-car trainsets and tighter frequencies failing to fund electrical substation upgrades.",
            "Morning rail commutes run smoothly year after year; standby transformer windings absorb excess peak heat and lose thermal insulation life.",
            "One hot July rush trips remaining overheated units offline consecutively, blacking out three downtown subway trunks instantly.",
        ],
        "generic_stall": "Metropolitan underground railways experience sudden traction-power outages and abrupt rush-hour shutdowns across core transit lines.",
        "remedies": {
            "stabilize": "Monitor transformer winding heat directly and pair electrical substation upgrades with railcar orders well before redundant thermal reserves run out.",
            "backfire": "Operate expanded ten-car peak rail timetables through summer heat and raise substation thermal trip ceilings while daily commutes run smoothly.",
            "mismatch": "Enforce ordered junction dispatch precedence across merging underground trunks so mutually held tunnel signals release stalled trains smoothly.",
        },
    },

    # =========================================================================
    # A7_Circular_Deadlock (8 cases; mismatch = A8)
    # =========================================================================
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Downtown Four-Way Signalized Box Grid",
        "sentences": [
            "Four intersecting one-way avenues carry evening downtown commuters around a civic square beneath timed traffic lights.",
            "Rainy Friday crowds tempt drivers to creep into crowded corners on late amber phases missing open room past crosswalks.",
            "Northbound cars trap eastbound crosswalks, eastbound buses pin southbound lanes, and southbound traffic seals westbound turns closing the square.",
            "Green signals cycle repeatedly over stationary bumpers as movement ceases around the civic block.",
        ],
        "generic_stall": "Central civic street grids freeze into complete standstill despite active green traffic signal cycles.",
        "remedies": {
            "stabilize": "Install box-junction enforcement cameras requiring clear intersection exits and trigger single-direction flush cycles with officer preemption across locked downtown civic avenues.",
            "backfire": "Install extended multi-cycle signal timers and open curbside parking strips with secondary waiting pockets across locked downtown civic square avenues.",
            "mismatch": "Cap detour diversions off crashed downtown avenues firmly and steer regional commuters to outer beltways so crowded neighbor streets move freely.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Single-Track Freight Rail Passing-Siding Meet",
        "sentences": [
            "Regional freight consists pass opposing trains along a single-track mountain subdivision using two-mile passing sidings.",
            "A dispatch slip routes an oversized southbound manifest into a short siding whose rear locomotives foul the north turnout.",
            "An opposing northbound intermodal holds on the main track because the turnout remains fouled, while a trailing coal consist blocks the southern backup switch.",
            "Opposing freight trains remain pinned nose-to-switch across the canyon with rail traffic stopped in opposite directions.",
        ],
        "generic_stall": "Single-track mountain rail subdivisions experience total train immobilization across opposing freight services.",
        "remedies": {
            "stabilize": "Enforce length-checked dispatch interlocks ahead of siding meets and set binding reverse-move priority rules across blocked mountain rail divisions.",
            "backfire": "Set longer automated signal-hold timers ahead of siding meets and construct short unswitched stub spurs across blocked mountain rail divisions.",
            "mismatch": "Enforce daily train ceilings on emergency detours during washouts and hold non-urgent bulk consists at origin depots shielding adjacent corridors.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Narrow Canal Two-Way Lock Forebay Approach",
        "sentences": [
            "Commercial barges and fuel tankers transit an old narrow shipping canal whenever lockmasters alternate one-way fleets.",
            "Misread radio traffic lets an inbound tanker slip into the narrow forebay before an outbound grain barge clears the lock wall.",
            "A trailing tug occupies the sole turning widening behind that tanker, leaving neither vessel channel width to pass or back out.",
            "Canal lockages stop across opposite directions for six hours while hulls remain boxed inside concrete walls.",
        ],
        "generic_stall": "Inland shipping canals suffer halted two-way vessel transits and immobilized barge traffic outside lock chambers.",
        "remedies": {
            "stabilize": "Enforce central transponder entry tokens confirming clear basins and mandate tug backing priority protocols across narrow concrete lock forebays.",
            "backfire": "Grant four-hour wider canal transit scheduling windows and bolt standby waiting mooring pilings across narrow concrete lock forebays.",
            "mismatch": "Cap emergency barge diversions into narrow feeder canals during river floods and phase priority grain tows shielding branch waterways.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Hub Airport Dual-Alleyway Taxiway Cul-de-Sac",
        "sentences": [
            "Tight terminal concourse alleys guide arriving and departing jetliners whenever ground controllers alternate entry and pushback moves.",
            "Evening rushes prompt ground control to wave an arriving widebody into Alley B right as a departing jet backs off Gate 14.",
            "A second regional jet rolls behind the widebody, boxing wingtips with no space to taxi ahead or tow backward.",
            "Five active concourse gates lock solid while flight departures stall across the terminal.",
        ],
        "generic_stall": "Terminal concourse taxiways experience immobilized aircraft movements and frozen jetliner gate turnarounds.",
        "remedies": {
            "stabilize": "Enforce strict one-way alleyway token locks ahead of entry and prioritize outbound gate clearance across narrow terminal concourse departure ramps.",
            "backfire": "Grant longer pushback-clearance hold periods and paint secondary taxi staging boxes across narrow busy terminal concourse departure ramps.",
            "mismatch": "Cap weather-diverted flight arrivals tightly at regional hub ramp limits and route remaining airborne jets to distant secondary airfields.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Roll-On Roll-Off Ferry Deck Unloading Lanes",
        "sentences": [
            "Coastal vehicle ferries load heavy tractor-trailers and commuter sedans on multi-lane steel decks.",
            "Hurried weekend loading parks semi-trailers in bow lanes directly ahead of center-deck passenger cars.",
            "Port customs stops the lead trailer at the ramp gate as departing rigs pack the pier apron behind the stern, blocking forward departure and reverse backing together.",
            "Two hundred vehicles remain immobilized aboard the docked ferry while coastal sailings pause.",
        ],
        "generic_stall": "Coastal vehicle ferry terminals experience immobilized vessel unloading and suspended regional sailing turnarounds.",
        "remedies": {
            "stabilize": "Enforce lane-segregated boarding orders by customs status and reserve an empty pier bypass lane pulling blocked trucks off active ramps.",
            "backfire": "Authorize extended two-hour ferry dock turnaround blocks and stripe secondary pier apron staging bays beside active ferry unloading ramps.",
            "mismatch": "Cap emergency ferry diversions during bridge outages at safe deck capacity and run timed reservation shuttles shielding neighboring piers.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Automated Guided Vehicle Warehouse Aisle Grid",
        "sentences": [
            "Autonomous pallet carriers shuttle retail cartons through narrow two-way high-bay storage aisles guided by laser scanners.",
            "Firmware tweaks tighten safety boxes across four adjoining rack corners during peak evening picking.",
            "Four loaded carriers arrive at corners together, each yielding right-of-way to the robot occupying its target tile as trailing units box them in.",
            "Automated parcel picking stops across the warehouse wing with cartons stuck inside storage racks.",
        ],
        "generic_stall": "Automated high-bay fulfillment aisles experience widespread robotic carrier standstills and stalled parcel picking output.",
        "remedies": {
            "stabilize": "Convert high-bay rack aisles into one-way loops using central reservation tokens and priority preemption across busy warehouse aisle intersections.",
            "backfire": "Authorize extended automated robotic obstacle yield timers and stripe secondary overflow parking pockets across busy high-bay warehouse aisle intersections.",
            "mismatch": "Isolate failed automated sortation wings behind strict transfer caps and pause low-priority order drops so neighboring picking zones stay balanced.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Hospital Surgical Recovery and Ward Transfer Loop",
        "sentences": [
            "Medical centers move patients out of operating suites through post-anesthesia recovery rooms into inpatient surgical wards.",
            "Afternoon transport staffing gaps tangle bed handoffs across connected inpatient floors at once.",
            "Operating suites hold finished cases needing open recovery bays, recovery nurses need surgical ward beds, and ward discharges need escorts tied up by incoming transfers.",
            "Afternoon elective operations stop completely with patient transfers stuck across every inpatient surgical floor.",
        ],
        "generic_stall": "Hospital surgical suites experience stalled patient handoffs and halted operating-room turnover across inpatient floors.",
        "remedies": {
            "stabilize": "Assign a prioritized discharge-first transport team and open an ordered transitional recovery lounge across stalled inpatient hospital surgical floors.",
            "backfire": "Issue three-hour extended post-anesthesia recovery stays and open overflow hallway stretcher alcoves across stalled inpatient hospital surgical floors.",
            "mismatch": "Enforce tight diversion ceilings when regional trauma units fill and postpone elective admissions promptly so nearby hospitals stay balanced.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Marine Container Berth Crane-Rail Interference",
        "sentences": [
            "Ship-to-shore gantry cranes roll down one continuous wharf rail discharging paired berthed container vessels.",
            "Tight berth planning moors twin hulls bow-to-stern with priority hatches straddling the center crossover.",
            "Crane A cannot clear Bay 4 unless Crane B shifts south, Crane B requires Crane C clearance, and Crane C cannot pass beneath Crane A's extended boom.",
            "Giant wharf cranes stand idle above loaded hatches while container unloading stops on paired hulls.",
        ],
        "generic_stall": "Marine container wharves experience halted vessel unloading and idle gantry cranes across active ship berths.",
        "remedies": {
            "stabilize": "Assign non-overlapping crane rail sectors using chronological vessel-hatch sequences and priority boom-retraction protocols across twin container ship berths.",
            "backfire": "Issue twelve-hour longer vessel berth turnaround windows and bolt backup crane parking bumpers across twin container ship berths.",
            "mismatch": "Cap emergency vessel diversions from storm-closed neighboring harbors tightly at active crane capacity so surviving container piers stay fluid.",
        },
    },

    # =========================================================================
    # A8_Cascading_Spillover (8 cases; mismatch = A1)
    # =========================================================================
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Interstate Highway Parallel Arterial Diversion",
        "sentences": [
            "Elevated urban expressways carry regional freight trucks smoothly alongside parallel commercial boulevards and residential neighborhood commuter avenues.",
            "An overturned fuel tanker closes all four southbound interstate highway lanes during heavy weekday evening rush.",
            "Troopers funnel trapped highway trucks down a commercial boulevard packed at signal throughput, jamming cross-streets and pushing commuters down residential avenues.",
            "Total standstill sweeps across six parallel miles of metropolitan streets before dusk.",
        ],
        "generic_stall": "Metropolitan expressway and arterial street corridors experience rapidly spreading multi-roadway gridlock during peak commute hours.",
        "remedies": {
            "stabilize": "Close upstream highway ramps miles back, limit off-ramp exits onto parallel boulevards, and hold freight rigs at outer highway rest plazas.",
            "backfire": "Channel stranded interstate lanes onto the closest parallel boulevard via live officer signals and route trapped highway trucks onto adjacent city avenues.",
            "mismatch": "Activate upstream variable speed harmonization gantries and widen truck following spacing so minor brake taps fade prior to building highway stops.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Regional Airport Fog Ground-Stop Diversions",
        "sentences": [
            "A coastal hub airport handles ninety hourly landings while two smaller inland airfields serve commuter flights.",
            "Thick sea fog cuts coastal visibility beneath landing minimums during Friday evening arrivals.",
            "Controllers route the whole airborne arrival wave to the closest inland field crammed with commuter planes, exhausting ramp stands and fuel trucks as excess jets divert again to a third airfield.",
            "Ramp saturation topples regional airfields across three states as airborne airliners declare low-fuel priority.",
        ],
        "generic_stall": "Regional aviation networks confront saturated alternate airfields, exhausted ground fuel crews, and widespread flight diversions.",
        "remedies": {
            "stabilize": "Issue origin ground holds before takeoff and cap diverted landings per alternate field at open ramp and fuel-truck headroom.",
            "backfire": "Leave coastal-bound flights airborne on schedule and route diverted jets via priority clearances into the nearest inland alternate airfield through dense fog.",
            "mismatch": "Hold departing aircraft at terminal gates until spray pads vacate and stagger taxiway releases so freezing sleet queues cool down rapidly.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Coastal Container Port Strike Cargo Rerouting",
        "sentences": [
            "Four West Coast deepwater container ports divide trans-Pacific retail imports across dedicated regional rail corridors.",
            "A dockworker walkout shutters the largest southern container complex completely during autumn import peaks.",
            "Ocean alliances redirect scheduled vessels north to alternate ports congested across intermodal yards, jamming northern piers inside days and pushing fleets onward to Gulf piers.",
            "Inland rail backlogs and container delays sweep across maritime gateways nationwide.",
        ],
        "generic_stall": "National coastal container port networks suffer spreading terminal congestion and worsening inland rail freight delays.",
        "remedies": {
            "stabilize": "Cap emergency vessel diversions at open ports' available rail headroom and phase excess imports via deferred origin sailing holds across ocean lines.",
            "backfire": "Route disrupted container ships via automatic diversion clauses into the nearest open marine terminal supporting unbroken trans-Pacific weekly port calls.",
            "mismatch": "Build off-dock wheeled steel chassis depots and mount unloaded import containers upon customs release so coastal dockside turnaround delays stop compounding rapidly.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Urban Emergency Room Ambulance Diversion Network",
        "sentences": [
            "Five metropolitan trauma departments divide regional ambulance coverage across dense urban counties.",
            "A highway bus crash packs the downtown flagship trauma center completely inside forty minutes.",
            "Administrators shut the downtown ambulance bay and steer routine rigs to the closest community emergency room filled to trauma bed capacity, forcing it onto diversion an hour on.",
            "Diversion closures topple emergency wards outward as paramedics haul trauma cases forty minutes into suburban counties.",
        ],
        "generic_stall": "Regional hospital emergency networks suffer widespread ambulance diversion notices and sharply extended emergency transport times.",
        "remedies": {
            "stabilize": "Replace blanket bay closures with regional triage caps, activate rapid ward discharges inside the flagship center, and split critical cases.",
            "backfire": "Authorize instant ambulance transfers away from saturated urban wards via priority dispatch into the nearest community emergency room clearing flagship bays.",
            "mismatch": "Run fast hallway discharge lounges and deploy mobile triage nurses along intake doors so minor arrival waves cool patient boarding queues.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Cross-Country Freight Rail River-Bridge Outage",
        "sentences": [
            "Three transcontinental freight corridors move intermodal and chemical trains across midwestern rivers.",
            "Spring floodwaters wash out the main steel bridge abutment, cutting the busiest east-west freight trunk.",
            "Carriers redirect stranded trains across an alternate railroad's bridge corridor busy with seasonal freight convoys, jamming that route inside a day and pushing overflow traffic onto southern spans.",
            "Multi-day schedule slippage sweeps across continental freight lines from coast to coast.",
        ],
        "generic_stall": "Continental freight rail networks experience spreading multi-corridor delays and stalled intermodal crossings across midwestern rivers.",
        "remedies": {
            "stabilize": "Set daily detour train caps over surviving river bridges, pause non-urgent bulk departures, and transload priority parcels onto regional highway shuttles.",
            "backfire": "Route stranded east-west freight trains via automatic trackage clauses across the closest open alternate bridge supporting active national freight schedules.",
            "mismatch": "Build upstream flow-training wing dikes and enforce idle-speed prop limits near lock sills so turbulent wakes cool rapid river shoaling.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Regional Parcel Sortation Hub Conveyance Outage",
        "sentences": [
            "A national parcel carrier operates three regional overnight sortation hubs connecting Midwest plants with coastal cities.",
            "A substation fire halts automated belts inside the Indianapolis hub ahead of evening air arrivals.",
            "Routing software sends unworked air and ground trailers to the eastern hub running at peak belt load, packing chutes ahead of midnight and shifting overflow trailers to the southern hub.",
            "Missed next-day parcel deliveries sweep across half the national network inside two days.",
        ],
        "generic_stall": "National overnight parcel networks experience spreading hub sortation delays and deteriorating two-day delivery performance.",
        "remedies": {
            "stabilize": "Cap emergency hub rerouting at available chute headroom and shift lower-tier ground parcels to deferred two-day windows during conveyor repairs.",
            "backfire": "Configure parcel failover with priority trailer diversion across adjacent active sort centers ensuring published overnight parcel delivery cutoffs across regions.",
            "mismatch": "Divert unreadable cartons into manual inspection spurs upon one missed scan and install spacing gates so optical camera misreads fade quickly.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Metropolitan Subway Line Track-Fire Transfer",
        "sentences": [
            "Three parallel underground rail trunks and surface bus avenues carry half a million downtown office commuters home nightly.",
            "A third-rail electrical blaze halts trains along the blue trunk at five o'clock.",
            "Station staff herd stranded commuters down tunnels into the adjacent green line crowded at rush-hour platform density, forcing turnstile locks that push crowds into packed surface buses.",
            "Commuter transit breaks down across parallel underground and street corridors throughout downtown business districts.",
        ],
        "generic_stall": "Urban public transit corridors face crush-density platform crowding and spreading service disruptions across parallel routes.",
        "remedies": {
            "stabilize": "Meter entry gates along adjacent subway lines, run point-to-point charter buses down cleared curb lanes, and advise staggered office exits.",
            "backfire": "Guide stranded subway commuters via open transfer corridors into parallel underground platforms with free turnstiles absorbing displaced riders across transit lines.",
            "mismatch": "Install mid-route transit holding checkpoints and allow lightly loaded trailing coaches to express past packed curbs so bus gaps stay even.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Regional Cold-Storage Warehouse Ammonia Evacuation",
        "sentences": [
            "Three refrigerated distribution depots supply fresh dairy and produce nightly to six hundred neighborhood supermarkets.",
            "An ammonia cooling-line rupture forces evacuation of the main warehouse during Tuesday restocking.",
            "Logistics dispatch moves orphaned store orders to the northern depot running at full cold-dock utilization, exhausting reefer trailers and shifting unworked pallets to the southern depot.",
            "Bare dairy cases and late produce trucks spread county by county across the regional grocery chain.",
        ],
        "generic_stall": "Regional supermarket cold-chain logistics face spreading warehouse delivery failures and widespread store produce shortages.",
        "remedies": {
            "stabilize": "Bound emergency store transfers to available dock doors at surviving depots and switch orphaned stores to staple direct vendor runs.",
            "backfire": "Transfer nightly restocking orders from the evacuated warehouse via priority reassignment across adjacent regional depots ensuring full grocery store assortment.",
            "mismatch": "Install fast-closing vestibule air curtains and shut stalled refrigerated bays promptly so warm humid summer inflows stop accelerating evaporator coil frost.",
        },
    },
]
