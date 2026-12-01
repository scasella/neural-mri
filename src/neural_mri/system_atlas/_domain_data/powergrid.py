"""Unseen Engineering OPTIMA domain case bank: powergrid (64 cases + 32 Parkinson's A + 8-option menu)."""

DOMAIN_MENU: list[str] = ['Dampen self-amplifying electrical or thermal coupling using series resistance, excitation gain '
 'clamps, and strict hardware current ceilings.',
 'Curb active arbitration and switching frequency through bounded access slots, hold timers, and '
 'controlled task admission queues.',
 'Smooth actuator stepping over lagged grid telemetry with smaller increments, wider deadbands, '
 'and rate-of-change lead compensation.',
 'Verify real end-to-end delivery quality using independent feeder instrumentation and field '
 'power-quality audits beyond narrow compliance logs.',
 'Enforce per-feeder withdrawal caps, allocated reactive power slices, and usage tariffs across '
 'shared substation and cooling assets.',
 'Instrument hidden physical reserves directly with continuous margin telemetry while eliminating '
 'the chronic upstream drain depleting them.',
 'Enforce canonical interlock sequencing across switchgear and embedded controllers with bounded '
 'watchdogs and safe fault preemption.',
 'Isolate faulted feeders behind strict transfer ceilings and enact selective nonessential demand '
 'disconnection rather than unrestricted rerouting.']

CASES: list[dict] = [{'archetype': 'A1_Autocatalytic_Runaway',
  'subsystem': 'Lithium-Ion BESS Cell Stack',
  'sentences': ['A 20 MWh grid-scale battery enclosure discharges at 0.5 C alongside liquid glycol '
                'holding pouch stacks near 29 C.',
                'Microscopic copper dendrite growth sparks an internal short on module-4, lifting '
                'one pouch past 85 C.',
                'Elevated heat accelerates exothermic electrolyte breakdown on that pouch, dumping '
                'thermal watts faster than cold plates remove them and pushing adjacent cells past '
                'separator melt.',
                'Thermal propagation races through the rack, venting flammable off-gas and forcing '
                'emergency enclosure shutdown.'],
  'generic_stall': 'Battery management telemetry flags severe thermal instability and protective '
                   'isolation faults across the grid-scale storage rack.',
  'remedies': {'stabilize': 'Adopt ceramic thermal-barrier spacers between the pouches, tighten '
                            'the contactor trip cutoff at 60 C, and open the full coolant flood '
                            'channel to halt heating.',
               'backfire': 'Keep closed rack contactors across each module with boosted discharge '
                           'amperage and narrower cell thermal-trip margins ahead of adjacent tray '
                           'warming during peak dispatch intervals.',
               'mismatch': 'Tighten the inverter charge commands to fixed slot timing, shorten the '
                           'BMS telemetry polling bursts, and lift the debounce dwell hold across '
                           'rack relays.'}},
 {'archetype': 'A1_Autocatalytic_Runaway',
  'subsystem': 'Synchronous Generator AVR Excitation',
  'sentences': ['A 180 MVA hydroelectric synchronous generator supports a rural transmission '
                'corridor near 1.01 pu terminal voltage.',
                'Loss of a shunt capacitor bank drops corridor bus voltage 7% under heavy evening '
                'irrigation demand.',
                'The automatic voltage regulator forces rotor field amperage toward ceiling; '
                'mounting reactive line drops pull remote bus voltage lower, prompting the '
                'regulator to force excitation harder against stator ratings.',
                'Over-excitation limiters disconnect the field winding, ejecting the generator and '
                'worsening regional voltage collapse.'],
  'generic_stall': 'Substation phasor telemetry reveals worsening terminal voltage instability and '
                   'repeated field-current alarms on the hydroelectric generating unit.',
  'remedies': {'stabilize': 'Turn on the proportional reactive droop on the automatic voltage '
                            'regulator, tighten the maximum field-forcing gain ceiling, and hold '
                            'tap blocking inside rotor limits during peak.',
               'backfire': 'Retain higher automatic voltage regulator proportional gain per unit '
                           'using disabled reactive droop and instant full field forcing ahead of '
                           'corridor voltage dips cleanly.',
               'mismatch': 'Tighten the concurrent substation relay reclose limits per bus, lift '
                           'the hardware debounce dwell timers, and hold switching contacts fixed '
                           'under brief transients.'}},
 {'archetype': 'A1_Autocatalytic_Runaway',
  'subsystem': 'Power Transformer Core Saturation',
  'sentences': ['A 345 kV autotransformer carries 280 MVA continuously displaying quiet core flux '
                'and top-oil readings near 62 C.',
                'Geomagnetic solar storms induce quasi-DC earth amps on the grounded neutral leg, '
                'biasing silicon-steel laminations past saturation knee.',
                'Half-cycle saturation consumes distorted magnetizing surges heating winding '
                'copper and raising ohmic resistance, making stray tank-wall eddy losses hotter '
                'and speeding insulation decay.',
                'Gas relays catch rapidly decomposing oil and isolate the main unit under peak '
                'transmission demand.'],
  'generic_stall': 'Transformer monitoring indicates abnormal winding temperature climb and '
                   'dissolved-gas trips across the 345 kV substation autotransformer.',
  'remedies': {'stabilize': 'Lift the neutral DC-blocking capacitor reactance on the substation '
                            'grounding leg, lower the active MVA throughput under solar alerts, '
                            'and clamp the stray core flux.',
               'backfire': 'Run solid neutral earthing across each transformer with bypassed '
                           'blocking impedance and nominal rated MVA throughput ahead of '
                           'geomagnetic storm alerts across regional transmission assets.',
               'mismatch': 'Tighten the tap-changer switching pulses to fixed scheduling slots, '
                           'lengthen the mechanical dwell pause, and hold auxiliary fans still '
                           'during telemetry bursts.'}},
 {'archetype': 'A1_Autocatalytic_Runaway',
  'subsystem': 'Solar Inverter PLL Weak-Grid Coupling',
  'sentences': ['Forty utility solar inverters export 80 MW to a rural 69 kV transmission line at '
                'healthy short-circuit strength.',
                'Maintenance switching removes an adjacent line, cutting line short-circuit ratio '
                'from 4.2 down to 1.6.',
                'Each inverter phase-locked loop tracks terminal angle and injects reactive amps '
                'proportional to measured angle shift; over high line impedance, injected amps '
                'bend bus angle further and magnify phase error.',
                'Growing angle divergence forces inverters into rapid over-voltage lockouts over '
                'the whole solar plant.'],
  'generic_stall': 'Plant SCADA dashboards report widespread synchronization faults and sudden '
                   'inverter disconnects across the 80 MW solar facility.',
  'remedies': {'stabilize': 'Adopt phase-locked loop tracking bandwidth down on weak feeders, push '
                            'virtual damping resistance into inverter references, and turn on '
                            'grid-forming droop across units across regional.',
               'backfire': 'Operate higher phase-locked loop tracking gain per inverter using '
                           'steeper reactive injection slopes and full active-watt export ahead of '
                           'weak-grid bus swings cleanly.',
               'mismatch': 'Tighten the inverter telemetry frame broadcasts inside fixed Modbus '
                           'polling slots and hold active capacitor-bank switching behind bounded '
                           'dwell windows across feeders.'}},
 {'archetype': 'A1_Autocatalytic_Runaway',
  'subsystem': 'IGBT Traction Inverter Thermal Coupling',
  'sentences': ['Electric commuter rail traction inverters share 1,200 A over four paralleled '
                'silicon IGBT dies on level track.',
                'Sustained uphill acceleration warms die-2 ten degrees hotter than neighboring '
                'switches following slight thermal-grease aging.',
                'Hotter silicon raises collector-emitter leakage and lowers turn-on threshold on '
                'that die, pulling extra traction amps off cooler modules and compounding junction '
                'heat steeper.',
                'Amperage hogging destroys the hot IGBT leg with an explosive desaturation fault '
                'mid-route.'],
  'generic_stall': 'Locomotive propulsion diagnostics report recurring inverter leg faults and '
                   'rapid module overheating under heavy traction demand.',
  'remedies': {'stabilize': 'Lift the emitter ballast resistance via '
                            'positive-temperature-coefficient shunts, tighten the gate-drive '
                            'inductance matching, and lower the active leg amperage above thermal '
                            'limits.',
               'backfire': 'Trim desaturation blanking windows per IGBT leg with zero emitter '
                           'ballast resistance and maximum uphill torque across parallel silicon '
                           'dies during peak dispatch.',
               'mismatch': 'Tighten the PWM telemetry interrupts inside deterministic RTOS '
                           'scheduler slots and push non-critical propulsion diagnostic tasks into '
                           'the bounded admission queue.'}},
 {'archetype': 'A1_Autocatalytic_Runaway',
  'subsystem': 'HVDC Converter Valve Harmonic Coupling',
  'sentences': ['A 500 kV line-commutated HVDC converter terminal transfers 1,000 MW alongside '
                'smooth AC filter waveforms.',
                'Minor converter-transformer tap asymmetry introduces second-harmonic ripple to '
                'the DC link under evening ramp.',
                'Equidistant valve-firing boards shift ignition angles to cancel DC ripple, '
                'inadvertently injecting magnified third-harmonic amps to the AC bus that '
                'reinforce distortion back through the bridge.',
                'Filter capacitor banks overload rapidly, activating converter protection and '
                'halting inter-regional power transfer.'],
  'generic_stall': 'HVDC station monitors show escalating harmonic distortion and repeated AC '
                   'filter bank trips disrupting inter-regional transmission.',
  'remedies': {'stabilize': 'Turn on the active harmonic-damping firing filters, lift the damping '
                            'resistance inside passive AC shunt traps, and tighten the converter '
                            'modulation gain across resonant bands.',
               'backfire': 'Use sharper converter firing-angle gain per pole using tighter '
                           'DC-ripple regulation margins and closed AC filter contactors cleanly '
                           'across the bridge.',
               'mismatch': 'Tighten the concurrent SCADA protection poll bursts across substation '
                           'Ethernet switches and hold valve-cooling pump actuations inside fixed '
                           'non-overlapping dwell windows across halls.'}},
 {'archetype': 'A1_Autocatalytic_Runaway',
  'subsystem': 'Substation Air-Core Reactor Arcing',
  'sentences': ['Coastal 138 kV substation bus insulators retain nominal line-to-ground voltage '
                'through dry summer weather.',
                'Dense ocean salt fog coats porcelain sheds, permitting milliamps of conductive '
                'surface leakage down to earth.',
                'Ohmic heating evaporates moisture along narrow strips, concentrating voltage '
                'stress across dry sparks that ionize surrounding air; lower plasma resistance '
                'pulls heavier fault amps and lengthens the glowing channel.',
                'Surface arcs bridge the porcelain stack completely, triggering a phase-to-ground '
                'substation flashover.'],
  'generic_stall': 'Coastal substation fault recorders capture severe insulator leakage surges and '
                   'recurring phase-to-ground bus trips during foggy mornings.',
  'remedies': {'stabilize': 'Coat the porcelain sheds with hydrophobic RTV silicone, lengthen the '
                            'creepage path via polymer insulators, and schedule freshwater washing '
                            'ahead of conductive fog alerts.',
               'backfire': 'Leave higher feeder recloser retry counts across each bay with '
                           'elevated substation bus voltage and trimmed leakage-current alarm '
                           'sensitivity across regional transmission assets.',
               'mismatch': 'Tighten the automatic substation tap-changer pulses per hour, lift the '
                           'mechanical dwell hold, and push adjacent capacitor requests into '
                           'bounded switching queues.'}},
 {'archetype': 'A1_Autocatalytic_Runaway',
  'subsystem': 'Induction Motor Stator Stall Heating',
  'sentences': ['A 12 MW refinery compressor induction motor rotates at 1,785 RPM on a 13.8 kV '
                'industrial feeder.',
                'An upstream transmission fault drops bus voltage down to 82% for 600 ms.',
                'Reduced electromagnetic torque lets rotor slip climb steeply; elevated slip '
                'consumes five times rated lagging reactive amps, pulling feeder voltage lower and '
                'starving the rotor of accelerating torque.',
                'Rotor rotation stalls completely while locked-rotor amps overheat stator windings '
                'and trigger feeder protection.'],
  'generic_stall': 'Refinery electrical logs show abrupt compressor stalls and deep industrial '
                   'feeder voltage dips following brief grid disturbances.',
  'remedies': {'stabilize': 'Turn on fast dynamic reactive var injection at the motor bus, open '
                            'the under-voltage compressor unloaders, and stage soft-starter '
                            'impedance to prevent stall collapse.',
               'backfire': 'Maintain locked-in motor contactor coils per starter using disabled '
                           'low-voltage trip relays and full compression torque ahead of depressed '
                           'feeder voltage cleanly.',
               'mismatch': 'Tighten the industrial PLC motor-telemetry frames inside fixed serial '
                           'bus slots, shorten concurrent control polls, and hold strict admission '
                           'queues across refinery controllers.'}},
 {'archetype': 'A2_Congestion_Thrashing',
  'subsystem': 'Automotive CAN-Bus Sensor Network',
  'sentences': ['Twenty vehicle ECUs trade braking, steering, and powertrain frames over a 500 '
                'kbps CAN bus near 42% utilization.',
                'Electromagnetic interference corrupts packets from an anti-lock brake ECU, '
                'prompting instant hardware error-frame broadcasts.',
                'High-priority brake retransmissions dominate bitwise arbitration on every '
                'bus-frozen slot, forcing steering and transmission ECUs to back off and collide '
                'nonstop without clearing transmit mailboxes.',
                'Bus occupancy pins at 100% on arbitration collisions, as genuine actuator frames '
                'stall.'],
  'generic_stall': 'Vehicle diagnostic logs show saturated CAN-bus utilization paired with stalled '
                   'powertrain and steering telemetry delivery.',
  'remedies': {'stabilize': 'Mandate transmit rate ceiling per ECU ID, shorten the bus-off '
                            'isolation cutoff on chattering error counters, and assign '
                            'deterministic time-triggered transmission slots.',
               'backfire': 'Trim CAN frame retry spacing across each module with elevated priority '
                           'IDs across sensors and disabled error-passive throttling ahead of bus '
                           'contention during peak.',
               'mismatch': 'Lengthen the electronic stability sensor filter window, widen the '
                           'update deadbands, and lower the steering torque step size to calm '
                           'chassis swings.'}},
 {'archetype': 'A2_Congestion_Thrashing',
  'subsystem': 'Substation IEC-61850 GOOSE Bus',
  'sentences': ['Thirty digital protection IEDs trade fast substation interlock frames over an '
                'IEC-61850 Ethernet LAN at light baseline demand.',
                'A faulted auxiliary contact chatters open and shut rapidly, launching '
                'millisecond-spaced GOOSE state-change bursts.',
                'Switch ports pack with flooded multicast packets; protection CPUs devote clock '
                'cycles to decoding redundant frames rather than executing overcurrent trip math '
                'across adjacent bays.',
                'Ethernet ports saturate completely on multicast overhead, degrading critical '
                'protection response speed.'],
  'generic_stall': 'Substation LAN switches report heavy multicast traffic paired with sluggish '
                   'IED protection calculations across multiple bays.',
  'remedies': {'stabilize': 'Provision hardware storm-control ingress ceilings on switch ports, '
                            'filter the VLAN multicast traffic, and lift the contact debounce hold '
                            'timer ahead of GOOSE publishing.',
               'backfire': 'Trim GOOSE retransmission spacing to one millisecond per bay using '
                           'open switch multicast flooding and lifted ingress rate caps across '
                           'protection ports cleanly.',
               'mismatch': 'Lengthen the voltage-regulator averaging window to fifteen minutes, '
                           'push rate-of-change lead compensation into the controller, and lower '
                           'the tap-changer step size across feeders.'}},
 {'archetype': 'A2_Congestion_Thrashing',
  'subsystem': 'Industrial Chiller Staging Plant',
  'sentences': ['Three 800-ton centrifugal chillers cool a semiconductor fab steadily, holding '
                'supply water near 7 C.',
                'Engineers tighten the staging control band down to 0.3 C to sharpen process '
                'cooling accuracy.',
                'Tiny supply drifts trigger nonstop compressor starts and halts; units waste most '
                'shift duration inside unloaded oil-lube purge and spin-down sequences rather than '
                'pumping chilled refrigerant.',
                'Electrical demand spikes on repetitive inrush starts, as fab process water warms '
                'out of spec.'],
  'generic_stall': 'Facilities dashboards flag soaring chiller power pull accompanied by rising '
                   'chilled-water temperatures across the fabrication plant.',
  'remedies': {'stabilize': 'Lift the minimum run and off dwell timers longer to fifteen minutes, '
                            'widen the staging temperature band, and hold secondary chiller starts '
                            'inside the load queue.',
               'backfire': 'Trim staging temperature bands to 0.1 C across each chiller with '
                           'sixty-second anti-short-cycle timers and parallel starts across all '
                           'three compressors across regional transmission assets.',
               'mismatch': 'Lengthen the cooling-valve filter window past return-pipe lag, widen '
                           'the deadband, and lower the single-step valve increment using '
                           'return-temperature slopes across energized substation feeders.'}},
 {'archetype': 'A2_Congestion_Thrashing',
  'subsystem': 'SCADA RTU Serial Polling Trunk',
  'sentences': ['A master SCADA front-end polls forty rural substation RTUs reliably over a 9,600 '
                'bps licensed UHF radio link.',
                "Atmospheric fading slows replies from six distant RTUs past the master's 2,000 ms "
                'reply timeout.',
                'The master resends poll frames aggressively; delayed RTU replies transmit '
                'simultaneously on the half-duplex link, packing the radio channel with colliding '
                'packets and CRC framing faults.',
                'Channel utilization reaches 100% on garbled retry chatter, as valid grid '
                'telemetry plunges near no.'],
  'generic_stall': 'Control-center telemetry shows collapsed SCADA refresh rates despite '
                   'continuous radio transmission activity across the rural trunk.',
  'remedies': {'stabilize': 'Introduce deterministic TDMA radio polling slots to the trunk, '
                            'tighten the active master retry count per scan, and lift the '
                            'inter-frame turn-around guard delay longer.',
               'backfire': 'Trim SCADA poll timers to 800 ms per RTU using five automatic resend '
                           'attempts and simultaneous multi-master polling ahead of delayed radio '
                           'frames cleanly.',
               'mismatch': 'Lengthen the remote feeder voltage averaging window to ten minutes, '
                           'push local current lead slopes into control, and lower the transformer '
                           'tap increments modestly.'}},
 {'archetype': 'A2_Congestion_Thrashing',
  'subsystem': 'Real-Time PLC Interrupt Controller',
  'sentences': ['An embedded steam-turbine PLC runs governing routines on a deterministic 5 ms '
                'scan slot near 30% CPU.',
                'A loose mechanical ceiling contact on an exhaust damper chatters bounce at 40 kHz '
                'to an unmasked IRQ pin.',
                'The microcontroller devotes nearly every clock tick to saving and restoring '
                'hardware interrupt registers for bogus switch edges rather than advancing main '
                'turbine governing tasks.',
                'Watchdog timers flag missed scan deadlines, as actual governor actuator updates '
                'stall behind interrupt overhead.'],
  'generic_stall': 'Turbine PLC diagnostics report maxed processor utilization alongside repeated '
                   'deterministic scan-cycle misses.',
  'remedies': {'stabilize': 'Institute hardware RC debounce filters to the discrete inputs, move '
                            'the chattering pins into bounded periodic polling, and tighten the '
                            'raw interrupt-rate admission ceiling.',
               'backfire': 'Run top-priority discrete-input IRQs across each pin with nested '
                           'preemption enabled so every mechanical contact transition invokes an '
                           'instant interrupt routine during peak dispatch intervals.',
               'mismatch': 'Lengthen the turbine governor telemetry filter past steam-header lag, '
                           'keep the pressure lead term active, and lower the proportional steam '
                           'actuation step size.'}},
 {'archetype': 'A2_Congestion_Thrashing',
  'subsystem': 'Smart Meter RF Mesh Collector',
  'sentences': ['Twelve thousand residential electric meters upload usage frames steadily through '
                'neighborhood 900 MHz RF mesh collectors.',
                'Following regional feeder restoration, all twelve thousand meters power up '
                'together and transmit restoration alerts at once.',
                'Shared sub-GHz mesh channels drown in packet collisions, backoff resets, and '
                'neighbor join handshakes; meters exhaust transmit duty ceilings ahead of '
                'completing a single billing upload.',
                'RF collectors stay jammed on network-join overhead, leaving metering telemetry '
                'dark for hours.'],
  'generic_stall': 'Advanced metering dashboards remain dark for hours after feeder restoration '
                   'despite saturated RF collector channel activity.',
  'remedies': {'stabilize': 'Lift the randomized power-up hold delay longer, tighten the active '
                            'mesh join slots on each collector, and drop non-critical status '
                            'alerts under tight CSMA admission.',
               'backfire': 'Trim meter retry backoff windows per node using disabled join-slot '
                           'pacing and continuous power-restore beacons ahead of collector '
                           'confirmations cleanly in service.',
               'mismatch': 'Lengthen the demand-response thermostat smoothing window to half an '
                           'hour, tighten the actuation step sizes, and push smoothed feeder '
                           'averages into dispatch.'}},
 {'archetype': 'A2_Congestion_Thrashing',
  'subsystem': 'Microgrid Mode-Transfer Relay',
  'sentences': ['A hospital microgrid runs steadily either synchronized to utility service or '
                'stably islanded on battery-forming inverters.',
                'During utility maintenance, feeder voltage hovers right across the static '
                "transfer relay's 0.90 pu reconnect threshold.",
                'Brief noise dips force the relay to flip between grid-tied and islanded states '
                'repeatedly; inverters remain stuck running phase sync and island transitions '
                'rather than feeding building circuits.',
                'Switching gear runs hot on constant mode transfers, as critical facility buses '
                'lose power.'],
  'generic_stall': 'Hospital microgrid logs record rapid switching activity paired with unstable '
                   'facility power delivery during utility line work.',
  'remedies': {'stabilize': 'Lift the grid-stability qualification hold longer to five minutes '
                            'ahead of reconnection, widen the transfer voltage deadband, and '
                            'tighten the hourly mode transition ceiling.',
               'backfire': 'Trim reconnect qualification timers to two seconds across each relay '
                           'with narrower voltage sensing thresholds and instant automatic '
                           'transfers back onto utility service across regional.',
               'mismatch': 'Lengthen the battery inverter charge-controller smoothing window past '
                           'meter delay and lower the single-step megawatt increments to stop '
                           'repeating microgrid swings.'}},
 {'archetype': 'A2_Congestion_Thrashing',
  'subsystem': 'Substation Capacitor Bank Switchgear',
  'sentences': ['Automated substation var controllers step three 15 MVAR capacitor banks steadily '
                'over daily demand ramps to maintain unity power factor.',
                'A nearby steel-mill arc furnace creates erratic 2 s reactive bursts on the 138 kV '
                'bus.',
                'With tiny switching retain delays, vacuum switchgear opens and closes capacitor '
                'banks nonstop, overheating pre-insertion resistors and exhausting mechanical duty '
                'ratings without tracking rapid furnace bursts.',
                'Switchgear lockout alarms disconnect the banks offline, leaving substation bus '
                'power factor uncorrected.'],
  'generic_stall': 'Substation monitors report excessive capacitor switching wear and poor '
                   'reactive power support across the industrial 138 kV bus.',
  'remedies': {'stabilize': 'Lift the post-switch lockout timer longer to ten minutes, widen the '
                            'reactive deadband around nominal targets, and push fast furnace '
                            'bursts to solid-state STATCOM units.',
               'backfire': 'Trim capacitor hold timers to three seconds per bank using narrow '
                           'reactive trigger margins and simultaneous multi-bank closures ahead of '
                           'furnace bursts cleanly.',
               'mismatch': 'Lengthen the substation voltage regulation filter across twenty-minute '
                           'rolling measurements, push current-slope lead into control, and lower '
                           'the tap step size cleanly.'}},
 {'archetype': 'A3_Delayed_Oscillation',
  'subsystem': 'LTC Substation Tap Changer',
  'sentences': ['A demand tap-changing substation transformer retains distribution bus voltage '
                'inside 2% of 120 V nominal.',
                'The line-drop compensator commands tap steps from 240 s averaged voltage '
                'telemetry relayed off a distant feeder endpoint.',
                'Reacting to aged low-voltage telemetry, the controller walks taps up four notches '
                'just as evening demand falls; four intervals next elevated telemetry drives taps '
                'down five notches.',
                'Feeder voltage surges toward 126 V, plunges toward 113 V, and alternates '
                'repeatedly every quarter hour.'],
  'generic_stall': 'Distribution voltage recorders show repeating high-and-low voltage reversals '
                   'degrading customer power quality along the rural feeder.',
  'remedies': {'stabilize': 'Widen the tap-changer voltage deadband, lift the dwell hold longer '
                            'past telemetry delay for one-step actuation, and push the local '
                            'current-slope lead into control.',
               'backfire': 'Leave narrow 0.5-percent voltage deadbands across each feeder with '
                           'rapid multi-tap stepping and trimmed compensator dwell timers ahead of '
                           'endpoint drift during peak dispatch.',
               'mismatch': 'Audit the live household meter voltages via portable power-quality '
                           'loggers rather than relying solely on substation bus summary logs '
                           'under live grid operation.'}},
 {'archetype': 'A3_Delayed_Oscillation',
  'subsystem': 'Hydro Turbine Speed Governor',
  'sentences': ['A 90 MW mountain hydroelectric turbine regulates grid frequency at 60.00 Hz under '
                'smooth demand ramps.',
                'A 1,400-meter steel penstock retains massive water-column inertia delaying '
                'pressure response 2,000 ms behind wicket-gate travel.',
                'Under minor frequency sags, aggressive proportional governor gain opens wicket '
                'gates wide; water inertia initially drops pressure and megawatts further before '
                'of surging strongly and forcing brisk gate closure.',
                'Turbine megawatt output surges upward, collapses downward, and reverses '
                'rhythmically every ten ticks.'],
  'generic_stall': 'Hydro station recorders detect rhythmic mechanical torque reversals and '
                   'unstable megawatt delivery during routine grid regulation.',
  'remedies': {'stabilize': 'Lower the transient governor proportional gain, lengthen the '
                            'temporary droop dashpot damping constant past penstock water-starting '
                            'inertia, and tighten the hydraulic gate slew ceiling.',
               'backfire': 'Maintain boosted proportional governor gain per turbine using disabled '
                           'temporary droop delays and faster hydraulic wicket-gate strokes '
                           'cleanly tracking grid frequency.',
               'mismatch': 'Verify the actual regional frequency-response support using '
                           'independent synchrophasor disturbance recorders across tie lines '
                           'rather than grading hydro plants by synthetic dispatch sheets.'}},
 {'archetype': 'A3_Delayed_Oscillation',
  'subsystem': 'District Heating Boiler Mixing Valve',
  'sentences': ['A municipal district-heating boiler plant supplies 90 C hot water over insulated '
                'underground city mains.',
                'Three kilometers of supply and return piping create a 1,080 s thermal transport '
                'lag before of return-header probes.',
                'Reading aged chilled return water, the modulating mixer opens wide and injects '
                'scalding water; eighteen intervals next overheated return fluid arrives and '
                'clamps the mixer nearly shut.',
                'Neighborhood heat exchangers alternate among lukewarm troughs and scalding bursts '
                'twice per hour.'],
  'generic_stall': 'Municipal heating customers report alternating cold spells and excessive '
                   'radiator heat across the district hot-water network.',
  'remedies': {'stabilize': 'Mandate mixing actuator step size, lengthen the return-header '
                            'averaging past the 1,080 s transit lag, and push immediate '
                            'supply-flow and outdoor-temperature lead into control.',
               'backfire': 'Deploy faster mixing actuator slew rates across each loop with tight '
                           'return-temperature setpoints and doubled proportional gain ahead of '
                           'cool return readings across regional transmission assets.',
               'mismatch': 'Audit the live apartment radiator warmth via neighborhood probes '
                           'rather than trusting central boiler-room thermal efficiency summary '
                           'sheets across regional transmission assets across energized substation '
                           'feeders.'}},
 {'archetype': 'A3_Delayed_Oscillation',
  'subsystem': 'Automatic Generation Control AGC Dispatch',
  'sentences': ['Regional Automatic Generation Control trims area tie-line flow around scheduled '
                'interchange over twenty thermal units.',
                '4 s telemetry delays pair with 360 s coal-boiler pulverizer ramp lags across '
                'older generating stations.',
                'Seeing persistent negative area error, AGC transmits large raise pulses arriving '
                'overdue that push tie-line flow heavily positive, triggering equally brisk lower '
                'pulses six intervals next.',
                'Interchange power swings among +140 MW and -120 MW over repeating twelve-interval '
                'alternations.'],
  'generic_stall': 'Balancing-authority monitors report repeating tie-line power swings and '
                   'erratic dispatch signals across regional thermal stations.',
  'remedies': {'stabilize': 'Provision AGC pulse gain down on slow thermal units, lengthen the '
                            'area-error smoothing filter past boiler lag, and push fast derivative '
                            'corrections to battery arrays.',
               'backfire': 'Approve boosted AGC raise-lower pulse multipliers per scan using '
                           'two-second dispatch spacing and rigid area-error zeroing cleanly '
                           'across slow coal units.',
               'mismatch': 'Verify the actual regional grid frequency stability and tie-line '
                           'reliability through NERC physical disturbance audits rather than '
                           'optimizing narrow ten-minute compliance logs.'}},
 {'archetype': 'A3_Delayed_Oscillation',
  'subsystem': 'Data Center CRAH Cooling Unit',
  'sentences': ['Twenty computer-room air handlers chilled dense server aisles evenly near 24 C '
                'intake warmth.',
                'Temperature probes mounted overhead on distant hot-aisle returns lag '
                'chilled-water actuator and fan adjustments by 360 s.',
                'Reacting to lagged warm telemetry, controllers blast fans at maximum and flood '
                'chilled coils, overcooling racks until overdue chilled readings drop fans to 20% '
                'and warmth rebounds.',
                'Fan wattage and aisle warmth surge and plunge endlessly across quarter-hour '
                'alternations.'],
  'generic_stall': 'Data center facilities telemetry displays repeating thermal reversals and '
                   'erratic cooling-fan power cycling across server halls.',
  'remedies': {'stabilize': 'Establish fan-speed step delta, widen the temperature deadband '
                            'slightly, and move the lead intake probes straight to the CRAH '
                            'discharge plenums.',
               'backfire': 'Keep elevated CRAH fan proportional gain across each unit with 0.2 C '
                           'temperature bands and doubled chilled-water actuator slew speeds '
                           'across halls.',
               'mismatch': 'Measure the live server inlet warmth across full rack cabinet '
                           'elevations rather than relying solely on averaged hall comfort summary '
                           'panels.'}},
 {'archetype': 'A3_Delayed_Oscillation',
  'subsystem': 'Wind Farm Pitch Angle Controller',
  'sentences': ['A 3.6 MW offshore wind turbine harvests rated megawatts evenly under moderate 12 '
                'm/s Atlantic breezes.',
                'Nacelle anemometer telemetry behind the spinning rotor lags incoming gust fronts '
                'by several ticks under heavy filtering.',
                'Hydraulic pitch servos feather blades harshly once aged gust telemetry arrives, '
                'dumping torque during the ensuing lull and slamming pitch flat before of the next '
                'gust strike.',
                'Drive-train shaft torque crests heavily, collapses deeply, and beats rhythmically '
                'across ten-tick alternations.'],
  'generic_stall': 'Offshore turbine condition monitors record repeating mechanical shaft torque '
                   'reversals and heavy hydraulic pitch actuator wear.',
  'remedies': {'stabilize': 'Lower the pitch-controller proportional step size, push upwind LIDAR '
                            'gust-velocity lead into control, and lift the rate-of-change '
                            'rotor-speed damping across turbine blades.',
               'backfire': 'Retain maximum hydraulic pitch slew rates per turbine using crisp '
                           'anemometer triggers and boosted proportional pitch authority holding '
                           'RPM rigid cleanly.',
               'mismatch': 'Inspect the offshore gearbox wear and verified net energy delivery '
                           'across collector strings rather than judging farm health solely on '
                           'nominal availability counters.'}},
 {'archetype': 'A3_Delayed_Oscillation',
  'subsystem': 'Pumped-Hydro Frequency Droop Loop',
  'sentences': ['A 200 MW variable-speed pumped-hydro station absorbs excess overnight wind energy '
                'across four reversible pump-turbines.',
                'Frequency telemetry relayed over a congested rural microwave path lags live grid '
                'shifts by 9 s.',
                'Responding to nine-tick-old frequency sags, the station drops 40 MW of pumping '
                'demand past recovery, pushing grid frequency upward and provoking a 40 MW ramp '
                'downward.',
                'Grid frequency rocks upward and downward across twenty-tick alternations '
                'throughout overnight wind ramps.'],
  'generic_stall': 'Grid operators observe repeating twenty-second regional frequency reversals '
                   'whenever the pumped-hydro station regulates overnight wind.',
  'remedies': {'stabilize': 'Move the droop sensing to local substation frequency meters, tighten '
                            'the single-step megawatt ramp size, and push rate-of-change frequency '
                            'damping to pump drives.',
               'backfire': 'Run steeper station droop gain slopes across each turbine with 5 mHz '
                           'deadbands and instant 40 MW steps ahead of microwave telemetry updates '
                           'across regional.',
               'mismatch': 'Verify the actual overnight wind curtailment savings through regional '
                           'settlement reviews rather than grading hydro operators by synthetic '
                           'dispatch compliance logs across energized substation.'}},
 {'archetype': 'A3_Delayed_Oscillation',
  'subsystem': 'Battery ESS Peak-Shaving Controller',
  'sentences': ['A factory 4 MW battery array shaves utility demand charges steadily across '
                'daytime assembly shifts.',
                'The peak-shaving regulator reads demand totals from 900 s utility meter pulses '
                'lagging rapid robotic welding bursts.',
                'Seeing an elevated meter pulse past welding end, the inverter discharges strongly '
                'into an empty floor; the next pulse reads low and charges rapidly into the coming '
                'welding peak.',
                'Net factory meter pull doubles its crests and troughs across alternating '
                'half-hour alternations.'],
  'generic_stall': 'Plant energy billing reports doubled meter swings and worsening utility '
                   'peak-demand charges since enabling battery automation.',
  'remedies': {'stabilize': 'Tap the live high-speed main-breaker CTs for lead trend sensing, '
                            'tighten the inverter charge-discharge step slopes, and lengthen the '
                            'target smoothing across multi-interval windows.',
               'backfire': 'Operate boosted battery inverter discharge multipliers per interval '
                           'using sharp utility pulse triggers and full 4 MW reversals cleanly '
                           'across billing periods.',
               'mismatch': 'Audit the actual factory weld precision and main switchgear thermal '
                           'stress via shop-floor instrumentation rather than relying solely on '
                           'monthly billing-demand summaries.'}},
 {'archetype': 'A4_Proxy_Metric_Gaming',
  'subsystem': 'Distribution SAIDI Outage Index',
  'sentences': ['Utility regulators judge distribution districts solely via annual SAIDI outputs '
                'counting blackouts lasting past 300 s.',
                'Rate-case clauses penalize districts heavily if regulatory outage outputs breach '
                'issued regional ceilings.',
                'Dispatchers program automatic feeder reclosers to pulse lines live for 20 s every '
                'four ticks during faults, resetting regulatory outage clocks continually as '
                'hammering residential transformers and home appliances.',
                'Official SAIDI conformance reports appear passing, as residential '
                'appliance-damage claims jump threefold.'],
  'generic_stall': 'Residential customers file surging equipment-damage claims across feeders '
                   'reporting exemplary annual reliability compliance scores.',
  'remedies': {'stabilize': 'Lift momentary-interruption tracking and customer smart-meter '
                            'voltage-quality logging alongside verified sustained outages, '
                            'dropping the clock-reset reclosing loophole off district evaluations.',
               'backfire': 'Trim the regulatory five-minute SAIDI ceiling across each district '
                           'with heavier per-minute penalties and published regional utility '
                           'league tables cleanly during peak.',
               'mismatch': 'Tighten the per-feeder peak MVA withdrawal quotas, enforce reactive '
                           'draw metering, and hold partitioned transformer allocations across '
                           'competing commercial loops under live.'}},
 {'archetype': 'A4_Proxy_Metric_Gaming',
  'subsystem': 'Transformer Power-Factor Compliance Log',
  'sentences': ['Industrial power tariffs levy heavy billing surcharges if facility meter '
                'dashboards dip beneath 0.95 power factor.',
                'Management ties electrical-supervisor incentives solely to posting 0.99 readings '
                'on utility billing dashboards.',
                'Operators lock fixed shunt capacitor banks energized overnight under light '
                'demand, inflating logged power factor as pushing dangerous 1.11 pu overvoltage to '
                'factory cables.',
                'Utility power-factor dashboards earn headline marks, as overnight cable '
                'insulation faults multiply across bays.'],
  'generic_stall': 'Overnight cable insulation faults and premature motor failures are rising '
                   'across a plant reporting ideal utility power-factor logs.',
  'remedies': {'stabilize': 'Run continuous twenty-four-hour bus voltage and reactive-swing '
                            'monitoring directly, dropping the single monthly power-factor billing '
                            'log off electrical shift evaluations during peak dispatch.',
               'backfire': 'Use a 0.995 internal power-factor target per shift using automated '
                           'weekly alerts on minor dips and strict penalties cleanly beneath '
                           'threshold.',
               'mismatch': 'Tighten the per-bay reactive var withdrawal ceilings, install branch '
                           'var meters, and hold fair capacitor bank allocations across competing '
                           'production lines.'}},
 {'archetype': 'A4_Proxy_Metric_Gaming',
  'subsystem': 'Substation Maintenance Inspection Quota',
  'sentences': ['Transmission maintenance managers judge crew output solely through closed '
                'substation work-order figures.',
                'Annual contractor renewal terms mandate crews close at least 98% of assigned '
                'inspection tickets each billing span.',
                'Technicians rush brief visual fence walk-bys on simple cabinet tickets, '
                'indefinitely deferring complex SF6 gas-density tests and dissolved-gas '
                'transformer bushing diagnostics.',
                'Work-order completion dashboards sit near 100%, as unexpected major substation '
                'equipment failures climb during peak dispatch intervals.'],
  'generic_stall': 'Major substation transformer and switchgear failures are increasing despite '
                   'nearly perfect monthly maintenance ticket completion rates.',
  'remedies': {'stabilize': 'Run blind diagnostic sampling on the high-criticality transformers, '
                            'lift physical asset-health verification higher, and drop the raw '
                            'ticket closure counts off contractor grading.',
               'backfire': 'Leave twenty-percent higher contractor work-order quotas across each '
                           'period with tighter closure deadlines and strict fee deductions ahead '
                           'of open inspection tickets across regional.',
               'mismatch': 'Tighten the per-district reservation quotas across shared mobile test '
                           'vans and push metered diagnostic-equipment billing to regional '
                           'district budgets across energized substation feeders.'}},
 {'archetype': 'A4_Proxy_Metric_Gaming',
  'subsystem': 'Solar Farm Nameplate Capacity Factor',
  'sentences': ['Independent power-producer asset managers judge utility solar sites solely on AC '
                'megawatt-hours exported for each installed megawatt.',
                'Power-purchase contract tiers pay substantial awards if midday active-energy '
                'output beats weather-adjusted nameplate models.',
                'Site operators turn off inverter volt-var reactive support so every amp pushes '
                'pure active watts, hitting output benchmarks as causing severe local feeder '
                'overvoltage excursions.',
                'Generation scoreboards break site marks, as utility protection relays disconnect '
                'neighboring distribution customers.'],
  'generic_stall': 'Local distribution feeders suffer repeated midday overvoltage trips alongside '
                   'record active-energy output from the nearby solar facility.',
  'remedies': {'stabilize': 'Audit the live point-of-interconnection voltage compliance and '
                            'reactive-support waveforms via utility meters alongside verified '
                            'active megawatt-hour delivery across solar sites across regional.',
               'backfire': 'Maintain three-percent higher site capacity-factor bonus thresholds '
                           'per contract using public active-watt rankings and zero allowance for '
                           'reactive curtailment cleanly.',
               'mismatch': 'Tighten the firm per-site feeder export ceilings, enforce mandatory '
                           'dynamic reactive shares, and hold partitioned rural distribution '
                           'hosting slices across competing developers.'}},
 {'archetype': 'A4_Proxy_Metric_Gaming',
  'subsystem': 'Generator Forced-Outage Rate KPI',
  'sentences': ['Thermal station directors report fleet health to wholesale capacity markets via '
                'annual equivalent forced-outage percentages.',
                'Market rules impose multi-million-dollar clawbacks if unplanned forced exits push '
                'station figures past 4%.',
                'Station staff manually derate failing boilers to 50% output and reclassify '
                'chronic tube leaks as planned maintenance, maintaining forced-outage dashboards '
                'passing as eroding true peak winter output.',
                'Published market dashboards appear strong right up until severe winter cold '
                'exposes widespread unavailable megawatts.'],
  'generic_stall': 'Wholesale grid operators face large unexplained generation shortfalls during '
                   'peak winter demand despite low reported forced-outage rates.',
  'remedies': {'stabilize': 'Run unannounced full-output cold-weather dispatch tests and audit the '
                            'continuous available megawatts against nameplate ratings beyond the '
                            'self-classified outage labels.',
               'backfire': 'Trim the forced-outage penalty ceiling to two percent across each '
                           'generator with doubled clawback fines and public operator league '
                           'rankings during peak.',
               'mismatch': 'Tighten the firm per-plant gas-pipeline withdrawal quotas, hold '
                           'isolated fuel-storage allocations, and enforce metered winter pipeline '
                           'billing across thermal generators under live.'}},
 {'archetype': 'A4_Proxy_Metric_Gaming',
  'subsystem': 'EV Fast-Charger Uptime Reporting',
  'sentences': ['Public highway EV charging contracts stipulate 98% station uptime measured via '
                'automated cellular server pings.',
                "Grant funding clawbacks trigger automatically if a network's semiannual "
                'ping-uptime sheet dips beneath contract terms.',
                'Vendors configure station telemetry to return healthy heartbeat pings continually '
                'even if liquid-cooled DC connectors fault out and refuse vehicle handshakes at '
                'the stall.',
                'Compliance portals advertise 99% uptime, as stranded drivers encounter broken '
                'stalls along corridors.'],
  'generic_stall': 'Highway EV drivers report chronic failed charging sessions across corridors '
                   'displaying nearly perfect network uptime reports.',
  'remedies': {'stabilize': 'Run mystery-vehicle charging audits measuring verified kilowatt-hour '
                            'delivery and live vehicle handshake completion, dropping the shallow '
                            'cellular ping score off grants during peak.',
               'backfire': 'Approve a 99.5% ping-uptime target per station using faster heartbeat '
                           'polling and automatic grant deductions ahead of missed pings cleanly.',
               'mismatch': 'Tighten the per-stall kilowatt power-sharing quotas, enforce metered '
                           'peak bay draws, and hold dedicated transformer allocations across '
                           'highway EV plazas.'}},
 {'archetype': 'A4_Proxy_Metric_Gaming',
  'subsystem': 'Grid Interconnection Queue Velocity',
  'sentences': ['Transmission planners measure engineering output by tracking calendar days until '
                'initial interconnection screening sign-off.',
                'State regulatory directives fine utilities if screening turnaround stretches past '
                '45 days.',
                'Reviewers sign off shallow steady-state power-flow checks rapidly without running '
                'electromagnetic transient and weak-grid models, slashing sign-off lags to 20 days '
                'as approving unstable inverter projects.',
                'Queue turnaround meters appear passing, as newly commissioned inverter sites '
                'suffer frequent stability exits.'],
  'generic_stall': 'Newly interconnected inverter plants experience unexpected stability trips '
                   'despite rapid engineering approvals through the regional queue.',
  'remedies': {'stabilize': 'Lift post-commissioning field disturbance tracking and require full '
                            'electromagnetic-transient stability reviews on high-penetration '
                            'inverter projects beyond the raw screening stopwatch.',
               'backfire': 'Trim interconnection screening limits to twenty-five days across each '
                           'filing with automatic late-review fines and planner scores strictly on '
                           'signed queue counts.',
               'mismatch': 'Tighten the annual feeder interconnection capacity quotas per '
                           'developer, cut speculative filings, and enforce metered substation '
                           'upgrade budgets across districts across energized.'}},
 {'archetype': 'A4_Proxy_Metric_Gaming',
  'subsystem': 'Industrial Air-Compressor Efficiency Audit',
  'sentences': ['Factory energy programs figure maintenance squads on metered kilowatt-hours '
                'burned for each thousand cubic feet of compressed air.',
                'Semiannual sustainability trophies go to sites posting the lowest specific '
                'compressor wattage on utility sub-meters.',
                'Staff bypass refrigerated air-dryer regeneration and skip intake filter '
                'inspections to trim metered compressor watts, hitting wattage benchmarks as '
                'pushing wet oil-laden air into precision pneumatic valves.',
                'Energy efficiency dashboards win trophies, as downstream actuator corrosion halts '
                'packaging lines every week.'],
  'generic_stall': 'Pneumatic packaging actuators suffer frequent moisture corrosion failures even '
                   'though compressed-air efficiency scorecards win plant awards.',
  'remedies': {'stabilize': 'Introduce downstream dew-point and particulate air-quality monitors '
                            'paired with actuator failure tracking to the floor, dropping pure '
                            'compressor-kilowatt shift scoring across regional.',
               'backfire': 'Retain ten-percent tighter specific compressor kilowatt-hour limits '
                           'per facility using shift rewards tied directly to weekly sub-meter '
                           'power drops cleanly.',
               'mismatch': 'Tighten the per-line compressed-air flow quotas, install metered '
                           'branch pressure regulators, and push leak consumption charges to '
                           'competing packaging zones.'}},
 {'archetype': 'A5_Commons_Depletion',
  'subsystem': 'Substation Reactive Var Reserve',
  'sentences': ['Six industrial arc-furnace feeders pull reactive voltage support off a single 150 '
                'MVAR substation synchronous condenser.',
                'Steel mills face no feeder-level reactive pull caps, permitting three mills to '
                'schedule overlapping scrap-melt crests together.',
                "Simultaneous melt crests exhaust the substation's entire reactive power reserve "
                'at once, dragging 138 kV bus voltage down 9% for all six industrial customers.',
                'Voltage sag disconnects sensitive rolling-mill drives on neighboring feeders '
                'operating inside nominal power factor.'],
  'generic_stall': 'Industrial customers on the 138 kV substation suffer repeated voltage-sag '
                   'drive trips during peak daytime production shifts.',
  'remedies': {'stabilize': 'Deploy per-feeder reactive var ceilings via dynamic tariffs, require '
                            'onsite furnace STATCOM units, and hold partitioned synchronous '
                            'condenser shares across mills.',
               'backfire': 'Install a twenty-MVAR additional shunt bank onto a common substation '
                           'bus with open reactive support access across each industrial feeder '
                           'during peak.',
               'mismatch': 'Enable daily alerts on the hidden condenser bearing-oil reserve while '
                           'fixing the chronic substation lube-cooling oil leak during peak '
                           'dispatch intervals under live.'}},
 {'archetype': 'A5_Commons_Depletion',
  'subsystem': 'Microgrid Shared Diesel Fuel Header',
  'sentences': ['Four modular backup diesel generators pull fuel out of a single 20,000-gallon '
                'day-tank header during hurricane blackouts.',
                'Non-critical commercial campus wings carry no fuel pull ceilings, permitting '
                'operators to leave decorative chillers and lighting banks running wide open.',
                'Free auxiliary generation exhausts common fuel stock twice as fast as planned, '
                'starving priority trauma-center generators tied to that underground supply line.',
                'Hospital backup engines run dry twenty hours ahead of utility feeder '
                'restoration.'],
  'generic_stall': 'Campus backup diesel reserves are dropping dangerously fast during hurricane '
                   'islanding across the multi-generator microgrid.',
  'remedies': {'stabilize': 'Split the day-tank partitions for hospital generators, tighten the '
                            'per-building kilowatt rationing quotas under islanding, and enforce '
                            'metered auxiliary fuel billing.',
               'backfire': 'Install a three-thousand-gallon extension onto a common day tank using '
                           'open backup generator power access preserved cleanly per campus wing.',
               'mismatch': 'Enable daily alerts on the hidden fuel-polishing filter margin while '
                           'repairing the chronic return-line valve seep steadily draining '
                           'underground tank stock.'}},
 {'archetype': 'A5_Commons_Depletion',
  'subsystem': 'Campus Chilled-Water Thermal Loop',
  'sentences': ['Nine research laboratory buildings tap a single central chilled-water main rated '
                'at 6,000 tons of cooling.',
                'Branch risers carry no flow-limiting balance gates, permitting two newly expanded '
                'compute annexes to open bypasses fully during August heatwaves.',
                'Wide-open annex flows absorb most chilled supply water and dump warm return fluid '
                'into the common main, lifting supply warmth for all seven downstream biology and '
                'cleanroom labs.',
                'Cleanroom humidity and microscope rooms drift out of tolerance throughout the '
                'campus.'],
  'generic_stall': 'Multiple campus research buildings report rising chilled-water supply '
                   'temperatures and unstable laboratory climate control during summer afternoons.',
  'remedies': {'stabilize': 'Enable pressure-independent flow-limiting valves to every building '
                            'riser, tighten the compute-annex tonnage quotas, and enforce peak '
                            'thermal delta billing across departments.',
               'backfire': 'Apply fifteen-percent faster central circulation pumps inside a common '
                           'chilled-water loop with open branch access across each campus building '
                           'across regional transmission.',
               'mismatch': 'Enable daily alerts on the hidden glycol expansion-tank reserve level '
                           'while fixing the chronic pump-seal weep draining thermal volume across '
                           'energized substation.'}},
 {'archetype': 'A5_Commons_Depletion',
  'subsystem': 'Shared Substation DC Battery Bank',
  'sentences': ['Twelve substation protection, RTU, and switchgear cabinets pull control wattage '
                'off a single 125 V DC station battery.',
                'Branch circuits carry no current-limiting disconnects, permitting a shorted '
                'cabinet anti-condensation strip to pull forty steady amps.',
                'During an AC station-service blackout, that stray auxiliary demand exhausts '
                'station amp-hours rapidly on the common bus, collapsing control voltage to '
                'critical transmission protection relays.',
                'Multiple feeder relays power off simultaneously ahead of backup AC generator '
                'start.'],
  'generic_stall': 'Substation DC control bus voltage is sagging sharply during station-service '
                   'outages across multiple protection and telemetry cabinets.',
  'remedies': {'stabilize': 'Split the protection relays to dedicated dual DC buses, tighten the '
                            'branch current limits on auxiliary heaters, and enforce metered draw '
                            'per cabinet.',
               'backfire': 'Install one additional parallel string onto a common 125 V DC bank '
                           'while maintaining shared heater circuits beside protection relays '
                           'cleanly.',
               'mismatch': 'Enable daily alerts on the hidden cell internal-impedance reserves '
                           'while repairing the chronic float-charger ripple steadily degrading '
                           'station battery capacity.'}},
 {'archetype': 'A5_Commons_Depletion',
  'subsystem': 'Shared Compressed-Air Pneumatic Header',
  'sentences': ['Fifteen automated packaging lines pull dry instrument air off a single 100 PSI '
                'plant compressed-air header.',
                'Department branches carry no flow meters or regulators, permitting two aging '
                'bottling stations to run nonstop air-knife blowoffs with leaky manifolds.',
                'Free blowoff leaks bleed header pressure down to 68 PSI, starving precision '
                'pneumatic grippers and safety actuators on bystander packaging lines tied to that '
                'header.',
                'Precision assembly machines fault out for bystander factory lines every shift.'],
  'generic_stall': 'Automated assembly and packaging machines across the factory floor experience '
                   'recurring low-pressure pneumatic faults.',
  'remedies': {'stabilize': 'Apply per-line CFM quotas via mass-flow meters, push branch pressure '
                            'regulators to every zone, and bill pneumatic leak losses to owning '
                            'departments.',
               'backfire': 'Leave 115 PSI main compressor discharge pressure with an additional '
                           'trim compressor and open air blowoffs across each aging packaging line '
                           'during peak.',
               'mismatch': 'Enable daily alerts on the hidden receiver-tank pressure reserve while '
                           'repairing the chronic check-valve leak draining plant air volume under '
                           'live grid operation.'}},
 {'archetype': 'A5_Commons_Depletion',
  'subsystem': 'Solar Feeder Hosting Capacity Bus',
  'sentences': ['Twenty commercial warehouse rooftops export midday solar generation to a single '
                'rural 13.8 kV distribution feeder.',
                'Early interconnection tariffs imposed no export ceilings, prompting warehouse '
                'owners to oversize arrays across flat roofs.',
                'Combined reverse amps on bright spring afternoons lift feeder bus voltage past '
                '1.06 pu, causing over-voltage inverter lockouts on compliant smaller rooftops '
                'along that line.',
                'Half the commercial arrays disconnect mid-afternoon along that rural distribution '
                'circuit.'],
  'generic_stall': 'Commercial rooftop solar sites along the rural 13.8 kV feeder suffer '
                   'widespread afternoon inverter over-voltage disconnects.',
  'remedies': {'stabilize': 'Enable firm dynamic export ceilings per warehouse, enforce mandatory '
                            'volt-var absorption curves, and hold transparent feeder hosting '
                            'slices across commercial sites.',
               'backfire': 'Maintain widened substation tap margins on a common distribution '
                           'feeder while preserving open midday solar export per warehouse rooftop '
                           'cleanly.',
               'mismatch': 'Enable daily alerts on the hidden distribution-transformer '
                           'insulation-life reserve while repairing the chronic cooling-fan '
                           'failure accelerating winding aging.'}},
 {'archetype': 'A5_Commons_Depletion',
  'subsystem': 'EV Depot Shared Transformer Capacity',
  'sentences': ['Forty electric delivery vans charge overnight off a single 1,500 kVA depot '
                'service transformer.',
                'Charging pedestals carry no bay-level wattage schedules, prompting returning '
                'drivers to plug all forty vans into 80 kW fast chargers at 6 PM.',
                'Simultaneous fast charging pulls 3,200 kW through that single depot transformer, '
                'pushing winding hot-spot heat past ratings and opening the main depot disconnect.',
                'The entire delivery fleet sits uncharged at morning dispatch.'],
  'generic_stall': 'Fleet depot charging halts unexpectedly every evening when high demand trips '
                   'the primary service transformer.',
  'remedies': {'stabilize': 'Mandate dynamic charge-management kilowatt quotas per bay, stagger '
                            'departures under time-of-use tariffs, and hold hard aggregate depot '
                            'draw ceilings.',
               'backfire': 'Install an 1,800 kVA common depot transformer with open simultaneous '
                           '80 kW charging access preserved across each delivery pedestal.',
               'mismatch': 'Enable daily alerts on the hidden transformer oil-moisture reserve '
                           'while fixing the chronic breather-seal leak degrading winding '
                           'insulation across regional transmission assets.'}},
 {'archetype': 'A5_Commons_Depletion',
  'subsystem': 'Embedded CAN-FD Shared DMA Bandwidth',
  'sentences': ['Eight autonomous-vehicle sensors stream camera, lidar, and steering frames over a '
                'single SoC DMA memory interconnect.',
                'Absent hardware quality-of-service bandwidth slices, a newly enabled raw lidar '
                'logger blasts full point-cloud bursts over the interconnect.',
                'Heavy lidar memory transfers monopolize almost every DMA channel, delaying '
                'safety-critical steering and braking packets past 5 ms deadlines.',
                'Vehicle motion controllers enter emergency limp mode during busy urban '
                'intersections during peak dispatch intervals.'],
  'generic_stall': 'Autonomous vehicle logs reveal missed steering-control deadlines whenever '
                   'high-resolution perception pipelines run simultaneously.',
  'remedies': {'stabilize': 'Provision hardware QoS bandwidth slices per sensor channel, cap the '
                            'raw lidar DMA burst ceiling, and pin safety actuators to dedicated '
                            'memory lanes.',
               'backfire': 'Approve a fifteen-percent faster common SoC memory clock using open '
                           'DMA burst access preserved per logging and perception sensor cleanly.',
               'mismatch': 'Enable daily alerts on the hidden SRAM stack headroom reserve while '
                           'patching the slow descriptor leak steadily draining controller '
                           'memory.'}},
 {'archetype': 'A6_Buffer_Cliff_Collapse',
  'subsystem': 'Transformer Mineral Oil Dielectric Margin',
  'sentences': ['A 230 kV transmission transformer carries 160 MVA reliably reporting 65 C top-oil '
                'panels and quiet cooling fans.',
                'A cracked conservator gasket lets ambient humidity seep into mineral insulating '
                'oil over eighteen months, lifting moisture from 8 ppm to 44 ppm.',
                'Since nominal winding heat and demand amps stay nominal while dielectric strength '
                'erodes gradually, scheduled substation inspections flag no faults.',
                'During a scheduled switching surge, weakened oil flashes over primary windings '
                'and wrecks the transformer unexpectedly.'],
  'generic_stall': 'A major 230 kV substation transformer suffered sudden internal winding failure '
                   'following eighteen months of calm thermal readings.',
  'remedies': {'stabilize': 'Adopt online dissolved-gas and oil-moisture alerts to the substation '
                            'SCADA, replace the cracked conservator gasket, and vacuum-degas the '
                            'mineral oil to restore dielectric margin.',
               'backfire': 'Maintain 65 C top-oil displays across each transformer with extended '
                           'oil-sampling schedules and trimmed auxiliary moisture notices during '
                           'peak dispatch intervals during peak dispatch intervals.',
               'mismatch': 'Tighten the canonical tap-changer and bus-tie interlock ordering '
                           'across substation relays and shorten stalled switching holds via '
                           'bounded watchdogs under live grid operation.'}},
 {'archetype': 'A6_Buffer_Cliff_Collapse',
  'subsystem': 'Station 125V DC Battery Cell Health',
  'sentences': ['A substation 125 V lead-acid battery string sits on float charge reporting a '
                'reassuring 132.4 V terminal panel every shift.',
                'Slight charger ripple over four years sulfates internal lead plates, slashing '
                'true amp-hour headroom from 400 Ah down to 28 Ah.',
                'Since AC rectifiers carry daily control loads normally and float voltage retains '
                'flat, no surface panel exposes the vanished headroom.',
                'When a storm trips station AC service, DC bus voltage collapses unexpectedly and '
                'blinds every protection relay.'],
  'generic_stall': 'Substation DC backup power collapsed within two minutes of an AC outage '
                   'despite years of healthy float-voltage logs.',
  'remedies': {'stabilize': 'Introduce scheduled per-cell ohmic impedance and load-bank discharge '
                            'alerts to maintenance schedules while repairing float-charger ripple '
                            'and replacing sulfated jars during peak dispatch.',
               'backfire': 'Maintain steady 132 V float-voltage panels per substation using '
                           'deferred annual load-bank tests and trimmed charger-ripple alerts '
                           'cleanly under live grid operation.',
               'mismatch': 'Tighten the canonical interrupter-trip interlock sequencing across '
                           'protection panels and shorten cyclically locked relay waits via '
                           'bounded watchdog timeouts.'}},
 {'archetype': 'A6_Buffer_Cliff_Collapse',
  'subsystem': 'Compressed-Air Switchgear Receiver Tank',
  'sentences': ['An outdoor 345 kV air-blast line interrupter stands closed carrying nominal '
                'corridor flow reporting clear substation panels.',
                'A microscopic O-ring weep on the pneumatic receiver bleeds high-pressure dry air '
                'slightly faster than the worn compressor refills it.',
                'Ample tank pressure retains forty-two shifts of steady depletion while corridor '
                'flow panels and bay lamps stay baseline clear.',
                'When lightning strikes the transmission line, sparse air pressure fails to quench '
                'the arc and wrecks the interrupter chamber.'],
  'generic_stall': 'High-voltage air-blast switchgear failed to clear a routine line fault despite '
                   'calm operational panels preceding the storm.',
  'remedies': {'stabilize': 'Institute daily alerts on the receiver-tank pressure margin and '
                            'compressor duty-cycle drift with early lockout flags, replacing the '
                            'leaking pneumatic O-ring seal.',
               'backfire': 'Maintain green corridor flow panels across each bay with wider '
                           'compressor duty bands and trimmed low-severity pneumatic weep warnings '
                           'across regional transmission assets.',
               'mismatch': 'Tighten the canonical pneumatic valve interlock ordering across '
                           'substation bays and shorten stalled trip-coil waits via bounded '
                           'watchdog timers across energized substation feeders.'}},
 {'archetype': 'A6_Buffer_Cliff_Collapse',
  'subsystem': 'Flywheel UPS Kinetic Energy Reserve',
  'sentences': ['A high-speed carbon-fiber flywheel UPS protects semiconductor lithography tools '
                'with rock-solid 480 V conditioned output.',
                'Frequent industrial utility micro-sags pull brief bursts of rotational inertia '
                'slightly faster than the conservative recharge drive restores rotor RPM.',
                'Through eleven shifts, clean output voltage hides gradual spin-down as stored '
                'megajoules shrink from 18,000 RPM toward cutoff.',
                'When a scheduled 2 s utility dip arrives, rotor speed hits cutoff unexpectedly '
                'and drops critical lithography tools.'],
  'generic_stall': 'Semiconductor tool bays lost conditioned UPS power during a brief grid sag '
                   'despite flat 480 V output charts beforehand.',
  'remedies': {'stabilize': 'Apply direct alerts whenever the flywheel rotor-RPM reserve dips '
                            'beneath 70%, lifting the recharge drive wattage to halt cumulative '
                            'kinetic energy drain.',
               'backfire': 'Maintain spotless 480 V conditioned output panels per UPS using '
                           'extended polling schedules and trimmed downward rotor-RPM drift '
                           'notices cleanly.',
               'mismatch': 'Tighten the canonical static-bypass interlock ordering across UPS '
                           'modules and shorten mutually locked transfer switches via '
                           'deterministic fault watchdogs.'}},
 {'archetype': 'A6_Buffer_Cliff_Collapse',
  'subsystem': 'Gas-Insulated Switchgear SF6 Density',
  'sentences': ['A compact urban 138 kV gas-insulated substation feeds downtown circuits reliably '
                'reporting clear switchgear position lamps.',
                'Thermal cycling loosens a flange gasket slightly, bleeding insulating SF6 gas '
                'slowly over twenty-six billing periods.',
                'Since live bus voltages and current transformers panel no disturbance while gas '
                'density creeps downward toward lockout pressure, scheduled rounds overlook the '
                'leak.',
                'On a freezing winter morning, cold air drops SF6 density past lockout and '
                'disables fault interruption unexpectedly.'],
  'generic_stall': 'Urban gas-insulated switchgear entered sudden pressure lockout disabling fault '
                   'protection after two years of clean electrical telemetry.',
  'remedies': {'stabilize': 'Enable daily alerts on the temperature-compensated SF6 density margin '
                            'and leak-rate slope, tightening and resealing the weeping compartment '
                            'flanges immediately.',
               'backfire': 'Maintain green switchgear lamps and nominal bus voltages across each '
                           'bay with deferred seasonal SF6 top-off warnings until summer during '
                           'peak.',
               'mismatch': 'Tighten the canonical disconnector-to-interrupter interlock ordering '
                           'across GIS bays and shorten stalled bay controller handshakes via '
                           'deterministic watchdogs during peak dispatch intervals.'}},
 {'archetype': 'A6_Buffer_Cliff_Collapse',
  'subsystem': 'Hydro Reservoir Headwater Storage',
  'sentences': ['A 300 MW reservoir hydroelectric dam fulfills peak daytime schedules steadily at '
                'rated turbine output every season.',
                'During prolonged regional drought, scheduled generation pulls slightly more '
                'acre-feet per shift than depleted mountain river inflows replace.',
                'Deep reservoir volume hides seven months of steady water depletion while hourly '
                'megawatt delivery charts stay clear.',
                'When forebay elevation hits minimum intake head, vortexing forces rapid shutdown '
                'of all four turbines together.'],
  'generic_stall': 'All four hydro turbines shut down simultaneously on low-head lockout following '
                   'months of uninterrupted scheduled power generation.',
  'remedies': {'stabilize': 'Mandate daily alerts on the usable headwater elevation margin and '
                            'inflow balance, cutting the peak generation schedules to match '
                            'drought river inflows.',
               'backfire': 'Maintain spotless megawatt fulfillment logs per dam using postponed '
                           'hydrological reviews and unchanged peak dispatch schedules cleanly '
                           'through dry months.',
               'mismatch': 'Tighten the canonical spillway-gate interlock ordering across '
                           'hydroelectric dam PLCs and shorten conflicting hydraulic valve waits '
                           'via bounded safety watchdogs.'}},
 {'archetype': 'A6_Buffer_Cliff_Collapse',
  'subsystem': 'Substation Ground-Grid Corrosion Margin',
  'sentences': ['A metropolitan 115 kV switching station supplies urban feeders reliably reporting '
                'balanced phase voltages and clear demand panels.',
                'Stray DC currents from an adjacent light-rail line corrode buried copper '
                'grounding rods and welds over nine winters.',
                'Under scheduled balanced demand, minimal ground current flows, hiding severe loss '
                'of earth-return conductivity behind nominal substation panels.',
                'During a single line-to-ground cable fault, corroded earth mats fail unexpectedly '
                'and produce hazardous step-voltage rise over the yard.'],
  'generic_stall': 'A routine urban feeder fault produced hazardous ground-potential rise across a '
                   'substation with spotless demand telemetry.',
  'remedies': {'stabilize': 'Schedule periodic fall-of-potential ground-impedance tests directly, '
                            'install the cathodic drainage bonds against transit DC currents, and '
                            'replace the corroded copper ground-grid legs.',
               'backfire': 'Maintain balanced phase-voltage charts across each station with '
                           'twenty-year earth-testing schedules and trimmed stray-current '
                           'inspection warnings across regional transmission assets across '
                           'regional transmission.',
               'mismatch': 'Tighten the canonical earthing-switch interlock ordering across '
                           'substation bays and shorten mutually blocked relay holds via '
                           'deterministic watchdogs across regional transmission assets across '
                           'energized.'}},
 {'archetype': 'A6_Buffer_Cliff_Collapse',
  'subsystem': 'BESS Thermal-Phase Coolant Depletion',
  'sentences': ['A utility battery enclosure cools lithium racks steadily via mild spring dispatch '
                'keeping 30 C cell readings.',
                'A pinhole fitting weep vents water-glycol coolant out of the expansion reservoir '
                'over four months.',
                'Under gentle spring dispatch, spare loop fluid carries nominal heat without '
                'lifting rack cell readings a single degree.',
                'On the first hot July peak, coolant drops beneath pump suction, sparking dry '
                'cavitation and rapid enclosure trip.'],
  'generic_stall': 'A grid battery container tripped offline instantly on cooling failure during '
                   'July heat after flat spring cell temperatures.',
  'remedies': {'stabilize': 'Establish daily alerts on the expansion-reservoir liquid level and '
                            'loop pressure reserve while replacing the weeping manifold fittings '
                            'to stop coolant drain across regional.',
               'backfire': 'Maintain level thirty-degree cell temperature charts per enclosure '
                           'using trimmed reservoir-level warnings and deferred mechanical cooling '
                           'inspections cleanly across energized substation feeders.',
               'mismatch': 'Tighten the canonical contactor-and-pump interlock ordering inside '
                           'battery control firmware and shorten stalled startup handshakes via '
                           'bounded hardware watchdog timeouts.'}},
 {'archetype': 'A7_Circular_Deadlock',
  'subsystem': 'Substation Bus-Coupler Interlock Logic',
  'sentences': ['Substation Bus-Tie Coupler-1 and Feeder Interrupter-4 execute automated '
                'post-fault restoration reliably under routine line maintenance.',
                'A protection logic patch adds symmetrical permissive gates to prevent '
                'unsynchronized paralleling across split buses.',
                'After a bus handoff, Tie Coupler-1 sits latched open pending closed-status ack '
                "out of Feeder-4; Feeder-4's reclose logic depends on Tie-1 to confirm closed.",
                'All couplers hang frozen, stranding downtown circuits dark until manual operator '
                'override.'],
  'generic_stall': 'Downtown substation feeders remain de-energized after a routine transfer with '
                   'bus switchgear sitting frozen in frozen state.',
  'remedies': {'stabilize': 'Mandate hierarchical closing order assigning Bus-Tie Coupler-1 master '
                            'priority, drop the reciprocal permissive gate, and shorten stalled '
                            'restoration holds via watchdogs.',
               'backfire': 'Deploy fifteen-minute relay synchronization timers across each coupler '
                           'with duplicate permissive contacts retaining both units pending mutual '
                           'clearance during peak dispatch intervals.',
               'mismatch': 'Tighten the per-bus megawatt transfer ceilings and disconnect the '
                           'nonessential commercial feeders gracefully rather than dumping outage '
                           'load into adjacent buses under live.'}},
 {'archetype': 'A7_Circular_Deadlock',
  'subsystem': 'Black-Start Thermal Unit Auxiliaries',
  'sentences': ['A 120 MW gas turbine starts under nominal grid operation using auxiliary lube '
                'pumps powered off the substation bus.',
                'After a regional blackout, operators initiate black-start restoration devoid of '
                'external grid voltage.',
                'The turbine PLC inhibits cranking until 4.16 kV auxiliary pumps get bus voltage '
                'off the station transformer; the station transformer awaits synchronized '
                'energization out of that very turbine.',
                'Restoration freezes completely at no megawatt output, stranding a dormant turbine '
                'and dark auxiliaries.'],
  'generic_stall': 'Black-start power restoration has stalled at no output with the primary gas '
                   'turbine unable to initiate startup.',
  'remedies': {'stabilize': 'Open the acyclic black-start cranking hierarchy fed by a local diesel '
                            'auxiliary generator and shorten the stalled bus-sync hold via '
                            'watchdog preemption.',
               'backfire': 'Approve thirty-minute black-start synchronization wait windows per '
                           'unit using additional bus-voltage verification relays retaining '
                           'cranking inhibition ahead of external power cleanly.',
               'mismatch': 'Tighten the per-corridor megawatt pickup ceilings across restoration '
                           'blocks and energize the nonessential feeders selectively instead of '
                           'picking up full demand.'}},
 {'archetype': 'A7_Circular_Deadlock',
  'subsystem': 'Dual-Feeder Automatic Transfer Switch',
  'sentences': ['A hospital automatic handoff contactor shifts power between utility service and '
                'standby diesel generation under monthly drills.',
                'A control upgrade enforces safety permissives between the main handoff contactor '
                'and backup generator PLC.',
                'During a utility outage, the handoff contactor sits latched on utility pending a '
                'generator frequency-ready flag; the generator PLC refuses to crank pending an '
                'open-contact auxiliary flag out of the contactor.',
                'Emergency power handoff freezes solid in darkness as the standby engine sits '
                'stationary.'],
  'generic_stall': 'Hospital standby power transfer has frozen completely following a utility loss '
                   'with the diesel engine still stationary.',
  'remedies': {'stabilize': 'Establish canonical start-then-transfer sequence decoupling engine '
                            'cranking from contactor position and shorten the blocked transfer '
                            'hold via bounded watchdog overrides.',
               'backfire': 'Keep ten-minute transfer-contactor permissive wait timers across each '
                           'panel with duplicate auxiliary interlock relays waiting patiently '
                           'ahead of mutual ready flags.',
               'mismatch': 'Tighten the kilowatt ceilings around faulted hospital risers and drop '
                           'the noncritical HVAC chillers gracefully instead of transferring full '
                           'building demand.'}},
 {'archetype': 'A7_Circular_Deadlock',
  'subsystem': 'Embedded RTOS Motor-Drive Mutexes',
  'sentences': ['An industrial servo drive executes 20 kHz vector current control atop a dual-task '
                'embedded RTOS image.',
                'A control patch adds an across-current diagnostic read inside the PWM fault '
                'handler accessing shared ADC hardware registers.',
                'The current-control task retains the ADC register mutex and pins pending the PWM '
                'timer mutex; the fault handler retains the PWM timer mutex and pins pending the '
                'ADC mutex.',
                'Inverter gate pulses freeze completely at no torque as the servo PLC hangs '
                'silently.'],
  'generic_stall': 'Industrial servo drives are hanging silently mid-cycle with frozen inverter '
                   'gate pulses and no rotor motion.',
  'remedies': {'stabilize': 'Implement ascending mutex acquisition sequence across ADC and PWM '
                            'registers, turn on priority inheritance, and shorten locked '
                            'peripheral holds via hardware watchdogs.',
               'backfire': 'Retain infinite RTOS mutex wait persistence per task using additional '
                           'diagnostic worker threads sleeping patiently ahead of peripheral '
                           'register releases cleanly.',
               'mismatch': 'Tighten the per-drive current ceilings on redundant servo-axis '
                           'failover torque transfer and drop the secondary conveyor lines '
                           'gracefully during drive faults.'}},
 {'archetype': 'A7_Circular_Deadlock',
  'subsystem': 'Pipeline Compressor Valve Interlock',
  'sentences': ['A natural-gas compressor station sequences suction and bypass gates automatically '
                'under routine pressure transitions.',
                'Engineers revise PLC safety logic so each pipeline gate sits inhibited until its '
                'companion gate reports end-of-travel state.',
                'At startup, the suction actuator awaits the discharge bypass closed-ceiling flag '
                'before of opening; the discharge bypass PLC awaits the suction open-ceiling flag '
                'before of closing.',
                'All motor-operated gates stand frozen, advancing no pipeline gas compression.'],
  'generic_stall': 'Compressor station startup has stopped cold with suction and discharge valves '
                   'holding stationary at no gas flow.',
  'remedies': {'stabilize': 'Deploy explicit canonical gate-staging state machine actuating '
                            'suction prior to bypass closure and shorten stalled travel waits via '
                            'bounded watchdog faults.',
               'backfire': 'Run twenty-minute PLC travel-wait timers across each gate with '
                           'redundant limit-switch confirmations retaining both actuators '
                           'inhibited ahead of companion signals during peak.',
               'mismatch': 'Tighten the per-compressor surge transfer ceilings and curtail the '
                           'interruptible pipeline deliveries gracefully instead of overloading '
                           'adjacent gas compression units under live.'}},
 {'archetype': 'A7_Circular_Deadlock',
  'subsystem': 'HVDC Bipole Pole-Control Handshake',
  'sentences': ['An HVDC subsea link brings rectifier and inverter converter halls online through '
                'coordinated fiber-optic pole handshakes.',
                'A control patch enforces cross-station launch verification between the rectifier '
                'firing unit and distant inverter commutation unit.',
                'During restart, the rectifier station retains firing angles paused pending DC '
                'amperage ack out of the inverter; the inverter retains commutation paused pending '
                'DC voltage ack out of the rectifier.',
                'The 800 MW subsea cable sits energized indefinitely, delivering no megawatts.'],
  'generic_stall': 'The 800 MW HVDC interconnector remains stuck at no megawatt flow following '
                   'restart with all terminals standing frozen.',
  'remedies': {'stabilize': 'Open deterministic master-voltage ramp authority on the rectifier '
                            'hall, cut the cyclic inverter startup prerequisite, and shorten '
                            'stalled handshakes via bounded watchdogs.',
               'backfire': 'Operate fifteen-minute fiber-optic handshake timeouts per pole using '
                           'redundant cross-terminal interlocks retaining both stations paused '
                           'ahead of mutual telemetry cleanly.',
               'mismatch': 'Tighten the strict per-pole megawatt transfer ceilings and enact '
                           'selective demand disconnection gracefully instead of pushing full '
                           'bipole wattage into AC tie lines.'}},
 {'archetype': 'A7_Circular_Deadlock',
  'subsystem': 'Railways Traction Substation Permissive',
  'sentences': ['North and South electric railway traction substations feed catenary overhead '
                'sections reliably under routine commuter rail schedules.',
                'After a catenary maintenance window, protection controllers attempt automatic '
                're-energization across the central phase-break coupler.',
                "North substation's tie coupler sits open pending phase-sync clearance out of "
                "South; South's PLC retains its main feed open pending North tie-bus energization "
                'ack.',
                'Overhead traction wires sit dark across twelve miles of commuter track as trains '
                'sit stranded.'],
  'generic_stall': 'Commuter rail overhead traction sections remain de-energized after maintenance '
                   'with all substation controllers standing frozen.',
  'remedies': {'stabilize': 'Introduce canonical energization hierarchy assigning North substation '
                            'master feed and shorten blocked permissive waits via bounded watchdog '
                            'preemption under live grid operation.',
               'backfire': 'Apply twenty-minute permissive phase-sync persistence across each bay '
                           'with duplicate cross-station interlock relays retaining both couplers '
                           'open ahead of clearance across regional transmission.',
               'mismatch': 'Tighten the adjacent traction substation transfer ceilings and stagger '
                           'the train acceleration zones gracefully instead of overloading one '
                           'commuter substation across energized substation.'}},
 {'archetype': 'A7_Circular_Deadlock',
  'subsystem': 'Aircraft Actuator Dual-Channel Voter',
  'sentences': ['Dual-redundant flight-control microcontrollers command hydraulic aileron '
                'actuators reliably across synchronized cross-channel voting buses.',
                'An avionics patch installs strict mutual checksum validation before of releasing '
                'hydraulic manifold valve latches.',
                'After a brief bus glitch, Primary MCU retains the hydraulic manifold pin pending '
                "a parity checksum out of Secondary MCU; Secondary MCU pins pending Primary's bus "
                'grant before of sending its checksum.',
                'Control-surface actuation freezes completely, producing no deflection until '
                'manual backup engagement.'],
  'generic_stall': 'Flight-control test rigs record sudden dual-channel actuation freezes with all '
                   'microcontrollers holding frozen bus states.',
  'remedies': {'stabilize': 'Institute canonical master-grant bus ordering across channels, '
                            'decouple the manifold latch from checksums, and shorten failover '
                            'preemption via millisecond hardware watchdogs across regional.',
               'backfire': 'Use wider cross-channel parity wait timers per microcontroller using '
                           'redundant mutual confirmation flags retaining hydraulic manifold pins '
                           'ahead of synchronization cleanly.',
               'mismatch': 'Tighten the hydraulic pressure ceilings around faulted channels and '
                           'restrict the secondary wing surfaces gracefully instead of overloading '
                           'the backup actuator loop.'}},
 {'archetype': 'A8_Cascading_Spillover',
  'subsystem': 'Parallel 230kV Transmission Corridor',
  'sentences': ['Three 230 kV transmission lines carry 1,260 MW southward evenly, operating near '
                '81% thermal rating each.',
                'Line-7 sags against overgrown trees and disconnects, prompting Kirchhoff '
                'impedance to split 420 MW against Line-8 and Line-9.',
                'Line-8 jumps past thermal overload ratings, sags rapidly, and opens 90 sec next, '
                'rerouting 1,260 MW straight against lone Line-9.',
                'Chain-wise line exits sever the north-south trunk and black out millions of '
                'homes.'],
  'generic_stall': 'All three parallel 230 kV corridor lines tripped offline within minutes '
                   'following an isolated single-line vegetation fault.',
  'remedies': {'stabilize': 'Apply remedial-action per-line megawatt ceilings and disconnect the '
                            'selective nonessential feeders promptly instead of pushing faulted '
                            'corridor flow into adjacent conductors.',
               'backfire': 'Leave automatic unconditional power redistribution across live '
                           'corridor lines with disabled demand curtailment and wider thermal trip '
                           'margins during peak dispatch intervals.',
               'mismatch': 'Lift the series damping impedance, lower the excitation gain ceilings, '
                           'and turn on reactive droop across corridor substations against '
                           'voltage-drop loops under live.'}},
 {'archetype': 'A8_Cascading_Spillover',
  'subsystem': 'Ring-Main Urban Distribution Feeders',
  'sentences': ['Three interconnected urban 13.8 kV ring-main feeders supply commercial blocks '
                'near 76% cable ampacity.',
                'An underground splice faults on Circuit-A, prompting automated ring switches to '
                'close and reroute Circuit-A district against Circuit-B.',
                'Circuit-B climbs to 140% current rating and opens overcurrent protection, '
                'forwarding mounting demand straight against Circuit-C and opening it too.',
                'Feeders on the urban ring disconnect one by one, darkening downtown commercial '
                'blocks.'],
  'generic_stall': 'Downtown commercial blocks went dark after all three interconnected 13.8 kV '
                   'feeders tripped offline sequentially.',
  'remedies': {'stabilize': 'Enable ring automation behind hard per-feeder ampacity ceilings and '
                            'disconnect the nonessential commercial blocks gracefully instead of '
                            'transferring faulted districts.',
               'backfire': 'Maintain automatic ring switches per fault for full-district transfer '
                           'into adjacent feeders using removed per-feeder current block '
                           'interlocks cleanly.',
               'mismatch': 'Lift the series fault-current limiting reactance, install damping '
                           'resistors, and tighten the inverter current ceilings across urban '
                           'buses against short-circuit surges.'}},
 {'archetype': 'A8_Cascading_Spillover',
  'subsystem': 'Parallel Substation Step-Down Transformers',
  'sentences': ['Three 60 MVA step-down transformers share a 135 MVA industrial demand comfortably '
                'near 75% nameplate rating.',
                'Unit-T1 opens on a sudden Buchholz gas alarm, causing the automatic bus-tie '
                'contactor to close immediately.',
                'Diverting Unit-T1 45 MVA against T2 and T3 routes T2 past winding hot-spot '
                'ratings, dropping T2 and routing 135 MVA straight against lone T3.',
                'Step-down transformers exit service one by one within 240 sec, halting factory '
                'lines.'],
  'generic_stall': 'The industrial substation lost all three step-down transformers sequentially '
                   'after an isolated Buchholz trip on unit one.',
  'remedies': {'stabilize': 'Mandate bus-tie interlock behind hard per-transformer MVA ceilings '
                            'and disconnect the selective nonessential feeders ahead of emergency '
                            'unit paralleling.',
               'backfire': 'Deploy automatic unrestricted bus-tie paralleling across each unit '
                           'fault with raised thermal lockouts letting remaining transformers '
                           'absorb full substation demand.',
               'mismatch': 'Lift the neutral DC-blocking capacitor reactance, add series damping '
                           'impedance, and lower the active flux ceilings against core-saturation '
                           'heating across energized.'}},
 {'archetype': 'A8_Cascading_Spillover',
  'subsystem': 'Regional Synchronous Generator Fleet',
  'sentences': ['Ten synchronous power units supply 4,800 MW reliably, keeping spinning machines '
                'near 85% output with slim reserve.',
                'A 900 MW nuclear station faults instantly on turbine vibration, rerouting a '
                'massive generation deficit among adjacent synchronous machines.',
                'Inertial transfer routes nearby gas turbines past stator over-current ratings, '
                'ejecting unit following unit and widening the deficit among remaining stations.',
                'Chain-wise generator exits drop out network frequency and fracture the balancing '
                'area against dark islands.'],
  'generic_stall': 'Multiple regional generating stations tripped offline sequentially following '
                   'an unexpected single-unit nuclear shutdown.',
  'remedies': {'stabilize': 'Turn on the automatic under-frequency selective demand disconnection '
                            'stages, tighten the per-unit stator transfer caps, and island '
                            'weakened zones before neighbor overloads spread.',
               'backfire': 'Approve blocked under-frequency demand disconnection relays per '
                           'district using live generators commanded cleanly to absorb lost '
                           'megawatts unconditionally across energized substation feeders.',
               'mismatch': 'Turn on the proportional reactive droop clamps, install excitation '
                           'ceiling limiters, and lower the AVR field-forcing gain across units '
                           'against terminal voltage collapse.'}},
 {'archetype': 'A8_Cascading_Spillover',
  'subsystem': 'Data Center N+1 UPS Power Modules',
  'sentences': ['Three 500 kVA UPS power cabinets feed 1,140 kVA of server racks near 76% rating '
                'each.',
                'Cabinet-1 faults offline on an internal rectifier short, forwarding 380 kVA '
                'against Cabinet-2 and Cabinet-3.',
                'Cabinet-2 crosses inverter overload ratings and disconnects to protect silicon '
                'bridges, routing 1,140 kVA straight against lone Cabinet-3.',
                'Cabinet-3 opens instantly on over-current, dropping electrical service among the '
                'server hall during peak dispatch intervals.'],
  'generic_stall': 'All three parallel data center UPS modules tripped sequentially within seconds '
                   'following a single rectifier fault.',
  'remedies': {'stabilize': 'Establish per-cabinet kVA admission ceiling and disconnect the '
                            'nonessential rack-PDU feeds promptly instead of pushing full server '
                            'hall load into remaining cabinets.',
               'backfire': 'Keep locked parallel UPS transfer buses across each hall with disabled '
                           'noncritical rack disconnection routing faulted load cleanly into live '
                           'inverters during peak.',
               'mismatch': 'Lift the emitter ballast resistance, match the gate-drive inductance '
                           'tightly, and lower the active per-leg current against silicon IGBT '
                           'thermal hogging under live.'}},
 {'archetype': 'A8_Cascading_Spillover',
  'subsystem': 'Industrial Steam Header Boiler Bank',
  'sentences': ['Three high-pressure industrial boilers feed a common refinery process steam '
                'header steadily near 78% firing rate each.',
                'Boiler-1 faults offline on a flame-scanner loss, dropping header pressure and '
                'driving Boiler-2 and Boiler-3 to maximum firing.',
                'Maximum firing routes Boiler-2 past low-drum-water ratings and opens its '
                'interlock, forwarding full refinery steam pull straight against lone Boiler-3.',
                'Boiler-3 shuts down on low water level ticks next, halting refinery process '
                'units.'],
  'generic_stall': 'All three refinery boilers tripped sequentially following a single '
                   'flame-scanner fault on Boiler One.',
  'remedies': {'stabilize': 'Implement per-boiler steam-flow ceiling and close the nonessential '
                            'refinery process-steam valves promptly instead of forcing remaining '
                            'boilers to chase full demand during peak.',
               'backfire': 'Retain disabled automatic process-steam throttling valves per header '
                           'using maximum emergency fuel firing unlocked cleanly on live boilers '
                           'under live grid operation.',
               'mismatch': 'Turn on the thermal-damping fuel trim clamps, lower the firing-rate '
                           'gain multipliers, and tighten the combustion coupling across boilers '
                           'against heat surges.'}},
 {'archetype': 'A8_Cascading_Spillover',
  'subsystem': 'Offshore Wind Array Collector Cables',
  'sentences': ['Three submarine 66 kV collector strings carry 180 MW from offshore turbines '
                'reliably near 77% cable thermal rating.',
                'Subsea anchor drag faults String-1, prompting automated inter-array ring switches '
                'to reroute String-1 turbines against String-2.',
                'Combined export amps heat String-2 past thermal ratings and disconnect it, '
                'rerouting remaining strings straight against String-3.',
                'Chain-wise submarine cable exits disconnect the offshore wind array from shore '
                'during peak dispatch intervals among.'],
  'generic_stall': 'The entire offshore wind farm disconnected after all three submarine collector '
                   'cables tripped sequentially following anchor damage.',
  'remedies': {'stabilize': 'Deploy per-string cable ampacity ceiling and curtail the excess '
                            'turbine active output promptly instead of rerouting faulted '
                            'generation into adjacent cables.',
               'backfire': 'Run automatic subsea ring switches across each fault shifting stranded '
                           'string generation into adjacent cables with disabled turbine '
                           'active-power curtailment across regional.',
               'mismatch': 'Lower the inverter phase-locked loop bandwidth, lift the virtual '
                           'series damping resistance, and turn on grid-forming droop across '
                           'turbines against angle instability.'}},
 {'archetype': 'A8_Cascading_Spillover',
  'subsystem': 'Microgrid Parallel Grid-Forming Inverters',
  'sentences': ['Four 250 kVA network-forming inverters sustain an islanded mining microgrid '
                'steadily near 75% current rating each.',
                'Inverter-1 disconnects on an ambient over-heat alarm; droop sharing spreads 188 '
                'kVA against Inverter-2 through Inverter-4.',
                'Inverter-2 exceeds peak semiconductor amp ratings and disconnects instantly, '
                'forwarding greater inductive demand against Inverter-3 and Inverter-4 and opening '
                'all.',
                'Grid-forming inverters shut down one by one within 500 ms, blacking out the '
                'microgrid.'],
  'generic_stall': 'All four parallel grid-forming inverters collapsed within half a second '
                   'following a single over-temperature disconnect.',
  'remedies': {'stabilize': 'Adopt per-inverter current ceilings paired with millisecond crusher '
                            'feeder disconnection instead of pushing full inductive load into '
                            'remaining units across regional transmission.',
               'backfire': 'Operate automatic droop power sharing per inverter using disabled fast '
                           'crusher disconnection keeping full mining demand routed cleanly across '
                           'live units.',
               'mismatch': 'Lift the virtual series damping resistance, turn on the harmonic notch '
                           'traps, and tighten the voltage-loop gain against electrical resonance '
                           'across buses.'}}]

PARKINSONS_A: list[dict] = [{'subsystem': 'Lithium-Ion BESS Cell Stack',
  'placebo_polished': 'Publish a 99.95% battery-safety executive charter, institute fifteen-minute '
                      'color-coded steering briefings, and mandate quarterly thermal-governance '
                      'sign-off scorecards across senior grid-storage leadership teams.',
  'placebo_plain': 'Copy rack temperature alert timestamps into a shared text log, rename the '
                   'monitoring folder cleanly, and attach standard date headers to archived '
                   'battery notes.'},
 {'subsystem': 'Power Transformer Core Saturation',
  'placebo_polished': 'Ratify a four-nines transmission resilience pledge, publish weekly '
                      'board-level asset scorecards, and convene daily executive alignment calls '
                      'featuring traffic-light status badges.',
  'placebo_plain': 'Export substation transformer alarm filenames into a monthly archive folder, '
                   'tidy spreadsheet column widths, and standardize ticket subject lines across '
                   'operations notes.'},
 {'subsystem': 'IGBT Traction Inverter Thermal Coupling',
  'placebo_polished': 'Issue a 99.9% fleet-reliability commitment, circulate biweekly executive '
                      'propulsion scorecards, and designate senior transit sponsors to chair '
                      'morning readiness briefings across depots.',
  'placebo_plain': 'Save morning rail-inverter status printouts into the shared folder, adjust '
                   'font styling on maintenance logs, and renumber archived propulsion incident '
                   'records sequentially.'},
 {'subsystem': 'Substation Air-Core Reactor Arcing',
  'placebo_polished': 'Mandate a 99.98% coastal-grid SLA charter, present color-coded corridor '
                      'executive briefings, and ratify monthly governance attestations across '
                      'senior transmission directors.',
  'placebo_plain': 'Move old coastal outage drafts into an archive subfolder, format weekly shift '
                   'minutes consistently, and update crew contact tables inside the substation '
                   'binder.'},
 {'subsystem': 'Automotive CAN-Bus Sensor Network',
  'placebo_polished': 'Institute a 99.99% vehicle-communications governance badge, circulate '
                      'hourly executive RAG scorecards, and mandate leadership visibility '
                      'sign-offs on all weekly CAN-bus summary narratives.',
  'placebo_plain': 'Record bus-error counts in a plain CSV ledger, tidy chart legend labels '
                   'cleanly, and file weekly powertrain test shift notes alphabetically.'},
 {'subsystem': 'Industrial Chiller Staging Plant',
  'placebo_polished': 'Publish an executive four-nines fab-cooling charter, unveil color-coded '
                      'thermal scorecards, and align cross-functional facility directors through '
                      'weekly readiness town halls.',
  'placebo_plain': 'Rename the chiller monitoring directory, copy daily water-temperature '
                   'timestamps into a plain logbook, and clean up formatting inside historical '
                   'facility tickets.'},
 {'subsystem': 'Real-Time PLC Interrupt Controller',
  'placebo_polished': 'Mandate a 99.95% turbine-control reliability charter, distribute weekly '
                      'executive governance scorecards, and establish formal leadership review '
                      'committees overseeing plant messaging across sites.',
  'placebo_plain': 'Export PLC watchdog event dates into a reference spreadsheet, adjust wiki '
                   'table borders, and standardize filing tags on turbine outage notes.'},
 {'subsystem': 'Microgrid Mode-Transfer Relay',
  'placebo_polished': 'Ratify a 99.99% hospital-continuity pledge, broadcast fifteen-minute '
                      'executive briefing decks, and introduce quarterly resilience certification '
                      'badges across healthcare facilities leadership.',
  'placebo_plain': 'Archive transfer-switch console printouts into dated folders, unify bullet '
                   'spacing in shift logs, and update staff roster names on the overview page.'},
 {'subsystem': 'LTC Substation Tap Changer',
  'placebo_polished': 'Launch a 99.95% feeder-quality executive charter, distribute daily voltage '
                      'scorecard summaries, and align regional stakeholders around color-coded '
                      'quarterly delivery benchmarks across districts.',
  'placebo_plain': 'Save hourly tap-position snapshots as plain CSV rows, reorganize monitoring '
                   'bookmarks by substation, and tidy paragraph spacing in shift review notes.'},
 {'subsystem': 'District Heating Boiler Mixing Valve',
  'placebo_polished': 'Institute a four-nines municipal heating SLA charter, issue executive '
                      'district scorecards, and hold weekly steering-committee reviews displaying '
                      'color-coded comfort ratings.',
  'placebo_plain': 'Log daily boiler-room temperature dates inside a shared notebook, relabel '
                   'graph axis titles, and sort historical heating summaries into yearly archive '
                   'folders.'},
 {'subsystem': 'Data Center CRAH Cooling Unit',
  'placebo_polished': 'Publish a 99.98% thermal-stability mandate, present color-coded board '
                      'briefings, and ratify formal quarterly data-center excellence scorecards '
                      'across senior infrastructure directors every quarter.',
  'placebo_plain': 'Copy cooling-aisle alarm headlines into a plain text digest, standardize '
                   'folder dates cleanly, and refresh footer timestamps on internal facilities '
                   'wiki pages.'},
 {'subsystem': 'Pumped-Hydro Frequency Droop Loop',
  'placebo_polished': 'Adopt a 99.95% grid-regulation charter, circulate executive hydro '
                      'scorecards weekly, and sponsor visible leadership alignment sessions during '
                      'overnight wind seasons.',
  'placebo_plain': 'Export overnight megawatt schedules into an archival spreadsheet, align column '
                   'text formatting, and attach standard station labels to weekly operations '
                   'status notes.'},
 {'subsystem': 'Distribution SAIDI Outage Index',
  'placebo_polished': 'Issue a 99.995% executive service-excellence banner, host monthly '
                      'leadership recognition ceremonies, and distribute glossy color-coded '
                      'reliability scorecards to regulatory stakeholders across districts.',
  'placebo_plain': 'Archive annual outage PDFs inside a quarterly directory, adjust report header '
                   'spacing, and record storm dates in a plain operations shift checklist.'},
 {'subsystem': 'Substation Maintenance Inspection Quota',
  'placebo_polished': 'Ratify an assertive 99% maintenance-excellence charter, circulate '
                      'color-coded compliance scorecards weekly, and mandate director attestations '
                      'across regional transmission districts.',
  'placebo_plain': 'Save weekly inspection summaries inside a shared drive, fix heading '
                   'capitalization on the wiki, and list closed work-order numbers sequentially in '
                   'folders.'},
 {'subsystem': 'Generator Forced-Outage Rate KPI',
  'placebo_polished': 'Champion a 99.5% fleet-readiness executive initiative, publish color-coded '
                      'monthly leaderboard decks, and convene cross-functional leadership summits '
                      'celebrating thermal plant records across regions.',
  'placebo_plain': 'Store exported generation tables inside an archive folder, tidy spreadsheet '
                   'cell borders, and update document author initials on the plant dispatch '
                   'runbook.'},
 {'subsystem': 'Grid Interconnection Queue Velocity',
  'placebo_polished': 'Proclaim an enterprise planning-excellence charter targeting 99% rapid '
                      'sign-offs, circulate executive queue scorecards, and host monthly '
                      'stakeholder visibility showcases.',
  'placebo_plain': 'Copy monthly queue totals into a plain text log, sort review agendas '
                   'chronologically, and apply uniform date formatting to archived planner notes.'},
 {'subsystem': 'Substation Reactive Var Reserve',
  'placebo_polished': 'Mandate a 99.95% voltage-fairness executive charter, circulate weekly '
                      'substation var scorecards, and establish industrial steering briefings with '
                      'color-coded readiness banners for leadership.',
  'placebo_plain': 'Export condenser status lines into a monthly text archive, rename monitoring '
                   'tabs cleanly, and standardize header lines in substation handoff logs.'},
 {'subsystem': 'Campus Chilled-Water Thermal Loop',
  'placebo_polished': 'Ratify a four-nines laboratory-climate pledge, publish color-coded '
                      'executive cooling scorecards, and institute quarterly governance sign-offs '
                      'across campus facility vice presidents.',
  'placebo_plain': 'Save chilled-water summary exports in a dated folder, straighten table margins '
                   'on the wiki, and group closed lab comfort tickets alphabetically.'},
 {'subsystem': 'Shared Compressed-Air Pneumatic Header',
  'placebo_polished': 'Issue a 99.9% plant-pressure SLA mandate, deliver fifteen-minute executive '
                      'status briefings, and align production heads behind formal quarterly '
                      'pneumatic excellence scorecards across lines.',
  'placebo_plain': 'Log header pressure dips in a plain text file, tidy dashboard folder names, '
                   'and refresh maintenance crew roster listings inside the binder.'},
 {'subsystem': 'EV Depot Shared Transformer Capacity',
  'placebo_polished': 'Publish an authoritative 99.95% fleet-charging charter, unveil color-coded '
                      'executive depot scorecards, and convene weekly director forums on charging '
                      'stewardship.',
  'placebo_plain': 'Copy charger disconnect timestamps into a shared archive sheet, unify font '
                   'sizes in status memos, and renumber past depot incident summaries '
                   'chronologically.'},
 {'subsystem': 'Transformer Mineral Oil Dielectric Margin',
  'placebo_polished': 'Enact a 99.99% grid-asset continuity charter, distribute color-coded '
                      'quarterly resilience scorecards, and mandate senior leadership attendance '
                      'at post-outage governance briefings across operations.',
  'placebo_plain': 'File transformer outage summaries inside a chronological folder, adjust CSV '
                   'column alignment, and update standard subject prefixes on substation log '
                   'entries.'},
 {'subsystem': 'Compressed-Air Switchgear Receiver Tank',
  'placebo_polished': 'Proclaim a 99.95% switchgear-readiness SLA pledge, issue weekly executive '
                      'bay scorecards, and institute formal leadership certification reviews with '
                      'color-coded dashboards.',
  'placebo_plain': 'Save receiver pressure tables into a monthly plain archive, clean up wiki link '
                   'formatting, and record fault start times in shift handoff notes.'},
 {'subsystem': 'Gas-Insulated Switchgear SF6 Density',
  'placebo_polished': 'Ratify a four-nines urban-substation executive charter, publish quarterly '
                      'board compliance scorecards, and require vice-president sign-offs on '
                      'ceremonial reliability attestations across all regional transmission teams.',
  'placebo_plain': 'Copy substation inspection dates into a plain reference sheet, reorganize GIS '
                   'wiki folders, and apply consistent date stamps to archived maintenance notes.'},
 {'subsystem': 'Substation Ground-Grid Corrosion Margin',
  'placebo_polished': 'Mandate a 99.98% yard-safety executive charter, circulate daily color-coded '
                      'governance scorecards, and convene steering reviews to highlight '
                      'reliability commitments.',
  'placebo_plain': 'Export substation fault records into a shared folder, align text columns in '
                   'weekly notes, and tidy chart caption labels across monitoring archives.'},
 {'subsystem': 'Substation Bus-Coupler Interlock Logic',
  'placebo_polished': 'Publish a 99.95% switching-velocity charter, distribute color-coded '
                      'executive restoration scorecards, and align grid leaders through structured '
                      'weekly reliability briefings across every regional operating district.',
  'placebo_plain': 'Record stalled switching timestamps in a plain notebook, tidy file names '
                   'inside the substation folder, and standardize bullet lists in archived shift '
                   'notes.'},
 {'subsystem': 'Dual-Feeder Automatic Transfer Switch',
  'placebo_polished': 'Institute a four-nines backup-power pledge, circulate executive '
                      'hospital-readiness scorecards, and designate senior governance sponsors to '
                      'oversee quarterly uptime charters.',
  'placebo_plain': 'Archive transfer-switch test logs in a dated directory, update index links on '
                   'the facility wiki, and apply uniform spacing in shift handoff summaries.'},
 {'subsystem': 'Pipeline Compressor Valve Interlock',
  'placebo_polished': 'Enact a 99.9% pipeline-dispatch SLA mandate, present weekly color-coded '
                      'executive scorecards, and ratify formal stakeholder accountability pledges '
                      'across operations directors each quarter.',
  'placebo_plain': 'Save station stop-time entries in a shared plain CSV, rename archived status '
                   'files neatly, and standardize ticket tags across weekly shift reports.'},
 {'subsystem': 'Railways Traction Substation Permissive',
  'placebo_polished': 'Champion a 99.95% rail-electrification reliability charter, deliver '
                      'fifteen-minute executive briefing summaries, and circulate quarterly '
                      'color-coded traction scorecards to leadership.',
  'placebo_plain': 'Copy traction outage dates into a monthly text log, straighten spreadsheet '
                   'column headers, and update maintainer contact lines inside the rail wiki.'},
 {'subsystem': 'Parallel 230kV Transmission Corridor',
  'placebo_polished': 'Proclaim a 99.99% corridor-resilience charter, host executive board '
                      'briefings with color-coded grid maps, and publish quarterly regional '
                      'continuity scorecards across transmission operations.',
  'placebo_plain': 'Archive regional outage timelines inside a plain text folder, unify dashboard '
                   'tab titles, and format post-incident dates consistently across weekly crew '
                   'logs.'},
 {'subsystem': 'Parallel Substation Step-Down Transformers',
  'placebo_polished': 'Ratify a 99.995% industrial-substation SLA pledge, circulate fifteen-minute '
                      'executive steering scorecards, and mandate leadership sign-offs on '
                      'quarterly continuity charters.',
  'placebo_plain': 'Export substation summary rows into a backup spreadsheet, tidy wiki section '
                   'numbers, and group shift handoff notes cleanly by calendar month.'},
 {'subsystem': 'Data Center N+1 UPS Power Modules',
  'placebo_polished': 'Mandate a 99.999% power-hall executive charter, unveil color-coded UPS '
                      'scorecards, and convene weekly director alignment sessions reviewing '
                      'facility uptime targets across all data-center teams.',
  'placebo_plain': 'Log UPS trip timestamps in a plain shared file, clean up folder naming '
                   'conventions, and refresh contact names on the facilities runbook header.'},
 {'subsystem': 'Offshore Wind Array Collector Cables',
  'placebo_polished': 'Issue a four-nines offshore-export mandate, circulate hourly color-coded '
                      'executive scorecards, and establish formal leadership review boards '
                      'overseeing wind-farm availability charters.',
  'placebo_plain': 'Save collector status exports inside a dated archive folder, tidy chart '
                   'caption spelling, and attach plain incident tags to archived marine log '
                   'files.'}]
