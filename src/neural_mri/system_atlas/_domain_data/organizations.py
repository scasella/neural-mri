"""Organizations, Law & Incentives native-mechanics case bank (8 archetypes x 8 cases = 64)."""

from __future__ import annotations

from typing import Any

DOMAIN_MENU: list[str] = [
    "Enact mandatory cooling periods, tiered sign-off hurdles, or diminishing payout schedules that curb escalating institutional actions.",
    "Meter active docket intake and hold new filings in pre-screening queues so active reviewers complete assigned cases.",
    "Pace staffing and policy adjustments in smaller increments anchored to leading operational indicators and multi-period averages.",
    "Verify substantive service quality through blind field inspections and tie promotions to diverse independent outcome records.",
    "Partition shared institutional budgets into metered departmental allotments backed by tiered internal chargebacks for excess draws.",
    "Audit underlying staffing slack or endowment principal directly and restore recurring revenue above ongoing institutional obligations.",
    "Mandate a numbered inter-agency sign-off sequence backed by automatic expiration timers that release stalled departmental holds.",
    "Enforce regional transfer ceilings and authorize strained offices to defer routine intake rather than swamping peer branches.",
]

CASES: list[dict[str, Any]] = [
    # =========================================================================
    # A1_Autocatalytic_Runaway (8 cases)
    # =========================================================================
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Civil Discovery Motion Retaliation",
        "sentences": [
            "Commercial trial chambers settle ordinary document requests in a single pretrial conference overseen by a magistrate judge.",
            "An appellate opinion lowered the evidentiary bar for shifting attorney fees during contested subpoena disputes on civil trial dockets.",
            "Filing a fee sanction provokes an answering brief demanding matching reimbursement, enlarging the monetary stake behind each subsequent motion.",
            "Modest vendor contract suits swell into stacks of collateral hearings whose hourly legal bills surpass the disputed contract.",
        ],
        "generic_stall": "Pre-trial discovery calendars are falling behind schedule and routine commercial disputes require repeated judicial intervention.",
        "remedies": {
            "stabilize": "Extend mandatory counsel conferral pauses to ten days and defer all attorney fee awards until final trial verdicts so interim subpoena motions yield shrinking financial payout.",
            "backfire": "Shorten reply clocks on contested subpoena objections and step up interim sanction multipliers with expedited fee motions so hesitant counsel produce disputed records promptly.",
            "mismatch": "Route arriving commercial motions through a clerk staging register and hold magistrate briefing calendars at twelve open discovery disputes per judge until active dockets clear.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Executive Equity Grant Ratcheting",
        "sentences": [
            "Publicly listed corporate boards anchor chief executive stock awards to multi-year cash flow and published industry compensation surveys.",
            "Advisory consultants urged corporate committees to position executive packages in the upper quarter of peer disclosures to project leadership stability.",
            "Boosting one chief executive package lifts the published industry median, prompting neighboring boards to enlarge next spring awards to preserve top-quarter rank.",
            "Annual executive equity climbs steadily through flat earnings seasons, provoking sharp proxy revolts from institutional pension funds.",
        ],
        "generic_stall": "Annual board compensation reviews have grown contentious and executive pay schedules are drifting away from operational fundamentals.",
        "remedies": {
            "stabilize": "Anchor chief executive stock vesting strictly to internal operating cash-return hurdles and freeze external peer-survey benchmarks across three consecutive annual proxy filings.",
            "backfire": "Set annual retention grants at the ninetieth percentile of fresh peer compensation surveys and cut multi-year vesting locks so the firm outbids rival boards.",
            "mismatch": "Stage incoming division pay proposals in a secretary screening log and hold compensation committee calendars at four executive reviews per fiscal quarter.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Emergency Procurement Waiver Proliferation",
        "sentences": [
            "Municipal purchasing bureaus award street paving contracts using sealed bids, surety checks, and independent engineer cost estimates.",
            "City council gave department directors broad authority to approve rapid sole-source waivers during urgent utility or pavement breakdowns.",
            "Unvetted waiver firms lay thin asphalt patches that crumble early, generating fresh urgent repair declarations that justify wider sole-source purchasing.",
            "Open competitive bidding shrivels to a small sliver of capital outlays as repeated patch contracts drain municipal street budgets.",
        ],
        "generic_stall": "Public-works contracting performance has degraded sharply and capital repair costs are straining municipal procurement accounts.",
        "remedies": {
            "stabilize": "Widen council co-signature coverage for repeat sole-source awards and expand competitive forty-eight-hour secondary bid windows for municipal street repairs exceeding fifty thousand dollars.",
            "backfire": "Trim mandatory surety-bond reviews and widen agency director waiver ceilings so public-works crews mobilize urgent paving contractors rapidly across city street corridors.",
            "mismatch": "Park incoming municipal repair requisitions in a central purchasing register so contract analysts finish vetting active sealed bid packets before opening fresh street construction files.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Whistleblower Bounty Tip Fabrication",
        "sentences": [
            "Revenue enforcement desks open formal tax examinations only when senior auditors corroborate detailed insider documentation.",
            "Amended tax legislation instituted generous flat awards payable upon the launch of an initial compliance desk inquiry.",
            "Early bounty checks capitalized organized syndicates hiring preparers to file mass speculative tips, expanding tip-office funding and drawing larger filing rings.",
            "Enforcement dockets clog with thin speculative filings; intricate corporate evasion schemes sit unexamined through multiple fiscal cycles.",
        ],
        "generic_stall": "Revenue informant intake desks are struggling with deteriorating case quality and prolonged examination delays across enforcement units.",
        "remedies": {
            "stabilize": "Defer informant payouts until collected tax assessments clear appeal and boost filing charges on repeat submitters filing unsubstantiated revenue tips.",
            "backfire": "Trim initial examiner corroboration checks and enlarge early tip payouts with streamlined intake forms to encourage broader reporting from regional taxpayers.",
            "mismatch": "Hold newly submitted informant tips in a clerk screening folder and cap active audit workloads at ten open files per senior revenue examiner.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Defensive Patent Portfolio Arms Race",
        "sentences": [
            "Core fabrication breakthroughs drove semiconductor patent portfolios over decades of steady multi-year laboratory investment.",
            "High-value injunction verdicts convinced licensing directors that cross-licensing leverage tracks raw application volume rather than engineering novelty.",
            "Surging incremental claims from rival chipmakers thicken the legal minefield, compelling corporate counsel to expand filing budgets to hold counter-suit parity.",
            "Circuit engineers spend weeks drafting marginal continuation specs; legal prosecution costs eclipse core laboratory research budgets.",
        ],
        "generic_stall": "Intellectual property prosecution budgets are climbing steadily while engineering groups report growing disruption to product development schedules.",
        "remedies": {
            "stabilize": "Levy escalating renewal tariffs on continuation drafts and require commercial product-map validation by senior engineering panels before authorizing fresh applications.",
            "backfire": "Remove technical novelty screening committees and fund inventor filing stipends for engineers drafting rapid defensive continuation claims before upcoming industry licensing negotiations.",
            "mismatch": "Hold incoming invention disclosures in a quarterly triage folder and cap active prosecution benches at eight pending specifications per patent counsel.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Legislative Omnibus Rider Accumulation",
        "sentences": [
            "Appropriations subcommittees debate departmental funding in compact standalone bills examined by subject-matter lawmakers.",
            "Chamber leaders tucked two regional highway grants into the schools funding bill to lock down undecided district votes.",
            "Visible concessions invite wavering caucuses to press for reciprocal earmarks as the price of floor support, bloating the bill and prompting loyalists to seek matching perks.",
            "Single budget statutes swell to thousands of unexamined pages passed at midnight carrying conflicting spending mandates.",
        ],
        "generic_stall": "Annual budget deliberations have grown unwieldy and legislative committees are struggling to pass coherent departmental appropriations.",
        "remedies": {
            "stabilize": "Mandate standalone floor roll calls on regional earmarks and extend reading pauses to seventy-two hours after committee amendments on budget bills.",
            "backfire": "Expand leadership floor amendment privileges and skip subcommittee hearing rounds with fast-track omnibus packaging to assemble broader multi-district voting coalitions before budget deadlines.",
            "mismatch": "Park incoming district funding drafts in a subcommittee screening log and hold active floor debate calendars to four pending appropriation bills.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Academic Journal Citation Cartel Inflation",
        "sentences": [
            "University tenure boards judge faculty scholarship using external reading letters and careful departmental study of published monographs.",
            "Provost offices linked departmental laboratory grants and tenure cutoffs to annual reference tallies indexed by commercial citation databases.",
            "Editorial boards formed reciprocal citing rings that lifted member journal metrics, pushing provosts to elevate promotion thresholds and drawing wider author circles into pacts.",
            "Paper bibliographies triple with padded mutual references; independent scholars stall in review despite rigorous published findings.",
        ],
        "generic_stall": "Faculty promotion dossiers have grown difficult to evaluate and departmental research incentives are drifting from scholarly substance.",
        "remedies": {
            "stabilize": "Drop raw intra-journal citations from tenure formulas and expand external peer reading evaluations of five selected manuscripts for every faculty promotion candidate.",
            "backfire": "Tighten annual publication citation minimums for faculty renewal and lift merit stipends for scholars publishing in journals posting steep citation jumps.",
            "mismatch": "Stage arriving tenure packets in a dean screening folder and hold active promotion committee reading lists at six faculty dossiers per academic term.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Insurance Bad-Faith Demand Escalation",
        "sentences": [
            "Casualty claims adjusters negotiate injury settlements off itemized hospital bills and established regional jury verdict schedules.",
            "Several landmark punitive rulings awarded triple policy limits after carriers missed short statutory reply clocks on opening demand letters.",
            "Fear of punitive verdicts pushes carriers toward quick over-limit payouts, lifting published settlement tables and prompting plaintiff counsel to mail steeper opening demands.",
            "Commercial fleet premiums climb steeply every renewal season; minor fender accidents ignite immediate policy-limit litigation.",
        ],
        "generic_stall": "Casualty settlement payouts are diverging sharply from documented medical costs and regional commercial insurance renewals face growing strain.",
        "remedies": {
            "stabilize": "Extend statutory cure windows to forty-five days for medical record verification and limit punitive extra-contractual damages to proven willful claim suppression.",
            "backfire": "Cut carrier reply clocks to ten days and boost statutory punitive multipliers with expedited bad-faith hearings to speed pre-suit injury settlement checks.",
            "mismatch": "Route arriving injury claims through a clerk intake register and limit active litigation dockets to thirty open files per senior casualty adjuster.",
        },
    },
    # =========================================================================
    # A2_Congestion_Thrashing (8 cases)
    # =========================================================================
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Municipal Building Permit Revision Desk",
        "sentences": [
            "City plan examiners carry residential blueprints from zoning intake to structural stamp across three uninterrupted weeks.",
            "A suburban construction surge tripled spring submissions, and bureau chiefs instructed examiners to open arriving blueprint packets the same morning.",
            "Reviewers juggle dozens of paused drawings, losing track of floor plans as zoning clearances expire mid-review and trigger fresh architectural submissions.",
            "Monthly issued building permits fall forty percent short of historical totals despite full desks logging maximum weekly overtime.",
        ],
        "generic_stall": "Residential permit turnaround has slowed markedly and contractors report prolonged delays despite full staffing across examination desks.",
        "remedies": {
            "stabilize": "Cut active examination desks down to eight open blueprint sets and route incoming residential plans through a clerk pre-screening register so examiners finish drawings.",
            "backfire": "Eliminate pre-intake completeness checks and assign every newly submitted residential blueprint packet to city plan examiners on filing day with zero staging.",
            "mismatch": "Adjust plan-examiner recruiting in modest quarterly cohorts anchored to early residential subdivision plat filings and rolling multi-year municipal building construction averages.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Appellate Court Oral Argument Calendar",
        "sentences": [
            "Intermediate appellate judges resolve briefed disputes briskly under compact reading dockets circulated weeks prior to oral argument.",
            "Expanded statutory appeal rights surged criminal appeals, leading chief clerks to load awaiting briefs onto panel calendars immediately.",
            "Swamped panels grant frequent continuances, prompting counsel to file supplemental memos on newer rulings as clerks check expired trial transcripts anew.",
            "Published appellate opinions drop well below historical norms; unresolved dockets climb higher each calendar quarter.",
        ],
        "generic_stall": "Appellate opinion output has fallen off pace and open briefs are accumulating across regional judicial divisions.",
        "remedies": {
            "stabilize": "Tighten panel sitting caps to twelve briefed appeals and park newly docketed cases in the clerk screening queue until open opinions issue.",
            "backfire": "Trim oral argument minutes per appeal and load twice the monthly brief volume onto the active regional judicial calendar with day-one panel assignments.",
            "mismatch": "Schedule appellate bench expansions in small annual increments informed by trial-court verdict volumes and rolling three-year appellate court filing averages.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Hospital Surgical Prior-Authorization Unit",
        "sentences": [
            "Utilization nurses approve elective operations swiftly off complete imaging scans and fresh pre-operative lab panels.",
            "Broader insurer coverage policies doubled weekly referral traffic, prompting managers to open concurrent charts upon clinic fax arrival.",
            "Diagnostic bloodwork expires over prolonged holding weeks, driving surgeons to upload updated labs that nurses sort and reconcile on stalled files.",
            "Completed surgical approvals plunge steeply below normal weekly output; nursing teams spend full shifts handling duplicate chart updates.",
        ],
        "generic_stall": "Elective surgical authorization clearances have slowed significantly and clinic coordinators face mounting administrative delays.",
        "remedies": {
            "stabilize": "Open a clerk intake triage tray for arriving surgical faxes and trim utilization nurse caseloads to fifteen open patient charts so labs stay valid.",
            "backfire": "Remove intake triage trays and expand morning chart assignments for utilization nurses with concurrent opening of arriving clinic surgical authorization faxes.",
            "mismatch": "Pace utilization-nurse recruiting in measured two-quarter increments guided by upcoming surgical booking forecasts and seasonal clinic referral trends across regional hospital networks.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "University Institutional Review Board",
        "sentences": [
            "Campus ethics panels clear human-subjects protocols smoothly off focused dockets circulated before committee voting.",
            "A federal research initiative tripled faculty submissions, leading provost staff to place arriving protocols straight onto the next committee agenda.",
            "Hurried panel debates issue provisional holds over cursory reads, spawning thick amendment binders that crowd future sessions with follow-up checks on older studies.",
            "Final study clearances plunge well below prior totals; university laboratories miss external grant launch dates across departments.",
        ],
        "generic_stall": "Human-subjects ethics clearances are lagging behind grant schedules and academic investigators report repeated committee delays.",
        "remedies": {
            "stabilize": "Add pre-meeting staff completeness checks and tighten voting dockets to twenty complete protocols so ethics panels render decisive clearances.",
            "backfire": "Shorten per-study committee debate minutes and assign fresh faculty submissions onto the next monthly ethics agenda with same-week full-board listing.",
            "mismatch": "Expand campus ethics committee rosters in small annual steps informed by early grant-proposal tallies and multi-semester university protocol review averages.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Corporate Security Clearance Adjudication",
        "sentences": [
            "Ninety-day adjudication cycles enable defense clearance officers to finish credit checks and employer interviews cleanly for new hires.",
            "Major aerospace awards doubled candidate pipelines, prompting bureau chiefs to assign newly hired employee folders straight to field officers.",
            "Stretched timelines push fingerprint records and employer verifications past statutory validity windows, forcing investigators to repeat expired reference calls on stale folders.",
            "Final clearances sink dramatically despite record field-investigation travel bills and overtime hours.",
        ],
        "generic_stall": "Employee security clearance determinations are taking markedly longer and staffing onboarding for new contracts has stalled.",
        "remedies": {
            "stabilize": "Open a pre-initiation staging pool for arriving candidate folders and cut active field caseloads to twenty concurrent files per officer so checks stay valid.",
            "backfire": "Launch background interviews on hire day for new applicants and step up concurrent open caseloads across adjudication officers to speed initial file processing.",
            "mismatch": "Adjust clearance-officer headcount in measured quarterly cohorts anchored to upcoming defense contract bid pipelines and rolling twelve-month federal contractor onboarding averages.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "National Patent Examination Art Unit",
        "sentences": [
            "Uninterrupted prior-art search days allow patent examiners to draft solid allowances or well-grounded initial rejections.",
            "Surging software applications swamped art-unit benches under office policies demanding preliminary review on queued files.",
            "Rushed superficial office actions spark waves of continuation petitions and counsel conferences forcing examiners to study forgotten technical claims anew.",
            "Net patent grants per examiner shrink sharply; pending technology examination backlogs stretch past four calendar years.",
        ],
        "generic_stall": "Patent examination throughput has deteriorated and applicants face multi-year waits across technology art units.",
        "remedies": {
            "stabilize": "Park incoming patent applications in the unexamined vault and cut active search benches to ten concurrent technical specs per examiner.",
            "backfire": "Tighten first-action response clocks and distribute pending software filings across examiner calendars with mandatory early preliminary actions per application.",
            "mismatch": "Pace examiner academy classes in modest semi-annual batches guided by early provisional filing trends and rolling multi-year examination pendency averages.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Child Welfare Foster Placement Intake",
        "sentences": [
            "County social workers secure durable foster placements using home visits, school transition coordination, and kinship interviews.",
            "Rising juvenile court removals prompted supervisors to assign newly removed children straight to permanent-placement worker caseloads.",
            "Overextended workers miss routine foster visits, causing placement breakdowns that send youngsters into emergency overnight shelters and fresh intake screenings.",
            "Permanent family matches plummet; caseworkers burn whole shifts cycling familiar children through short-term crisis homes.",
        ],
        "generic_stall": "Foster placement stability has weakened across the county and permanent family matches have dropped noticeably.",
        "remedies": {
            "stabilize": "Route initial removals through a short-term assessment desk and trim permanent-placement caseloads to twelve children per worker for thorough follow-ups.",
            "backfire": "Abolish preliminary assessment desks and assign newly removed youngsters to permanent-placement social workers on arrival day under expanded county caseload quotas.",
            "mismatch": "Adjust county foster-family recruitment drives in gradual quarterly waves informed by early juvenile-court petition volumes and multi-year placement stability records.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Software Enterprise Compliance Sign-Off Board",
        "sentences": [
            "Bank risk boards authorize vendor platform upgrades smoothly by running security assessments on isolated release packages sequentially.",
            "Digital modernization drives flooded weekly compliance meetings with parallel departmental upgrades admitted straight into testing.",
            "Overlapping vendor patches change underneath unfinished reviews, voiding earlier penetration scans and trapping compliance engineers in constant full test loops.",
            "Cleared production upgrades dwindle to a trickle; banking engineering groups postpone scheduled customer launches for months.",
        ],
        "generic_stall": "Enterprise platform compliance clearances have slowed sharply and scheduled banking software releases face recurring postponements.",
        "remedies": {
            "stabilize": "Stage arriving vendor upgrade requests in a release-readiness queue and cut weekly committee testing to six isolated software packages.",
            "backfire": "Trim test review intervals and admit awaiting departmental software upgrades onto the weekly compliance board under parallel concurrent security scanning.",
            "mismatch": "Expand compliance engineering staff in paced semi-annual steps guided by upcoming vendor procurement forecasts and multi-quarter banking release averages.",
        },
    },
    # =========================================================================
    # A3_Delayed_Oscillation (8 cases)
    # =========================================================================
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "State Nursing Licensure Training Quotas",
        "sentences": [
            "State health boards calibrate public nursing-school seats to keep hospital ward staffing balanced against clinical retirements.",
            "Workforce vacancy surveys publish twenty-four months past actual ward openings; boards nonetheless enact dramatic statewide seat swings upon each release.",
            "Expanded student cohorts graduate three years onward into saturated wards, prompting deep tuition-seat reductions that breed acute bedside shortages four years on.",
            "Regional hospitals experience costly travel-nurse crunches alternating with surpluses of newly licensed clinicians lacking ward posts.",
        ],
        "generic_stall": "Statewide nurse workforce supply has become erratic and hospital ward staffing is failing to match clinical demand.",
        "remedies": {
            "stabilize": "Cut annual nursing-school quota changes under five percent and incorporate live hospital preceptorship requests with retirement forecasts so graduation supply tracks openings.",
            "backfire": "Enforce forty-percent seat-quota swings and tie annual public college funding tightly to recent published vacancy bulletins for swift statewide hospital staffing correction.",
            "mismatch": "Verify graduate clinical competence through unannounced bedside skill exams and tie nursing-school accreditation to multi-year hospital patient-safety outcomes across every state region.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "District Attorney Plea Guideline Swings",
        "sentences": [
            "Predictable county charging manuals keep detention occupancy matched to courtroom trial schedules across ordinary fiscal years.",
            "Annual crime tallies and jail census summaries reach leadership twelve months late, sparking sweeping reversals in written plea directives.",
            "Harsh zero-plea mandates pack county cells six months onward, forcing abrupt mass dismissal sweeps that spur renewed repeat filings next autumn.",
            "County courts lurch between severe detention overcrowding and sudden waves of dropped criminal prosecutions.",
        ],
        "generic_stall": "County charging consistency has deteriorated and detention capacity is swinging unpredictably across fiscal quarters.",
        "remedies": {
            "stabilize": "Trim plea-bargain guideline changes to narrow quarterly increments anchored to weekly booking intakes and rolling county detention averages.",
            "backfire": "Shorten policy revision cycles and mandate full-scale charging directive overhauls when annual crime tallies cross target county benchmarks.",
            "mismatch": "Audit closed prosecution binders through blind appellate review panels and evaluate deputy promotions on evidentiary rigor and trial quality.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Public Transit Bus Operator Hiring Cycles",
        "sentences": [
            "Six-month commercial licensing academies prepare metropolitan bus operators to cover steady weekday commuter timetables.",
            "Operations chiefs fund oversized recruit classes after spikes on quarterly overtime sheets, halting recruitment completely once overtime figures soften.",
            "Large graduating classes reach garages months past ridership peaks, straining payroll budgets and prompting hiring freezes that spawn route cancellations two winters on.",
            "Commuter bus corridors cycle between missed rush-hour runs and idle extra-board operators crowding garage lounges.",
        ],
        "generic_stall": "Bus route reliability and operator payroll costs have fallen out of alignment across metropolitan transit garages.",
        "remedies": {
            "stabilize": "Keep baseline licensing academies running with small monthly class trims anchored to scheduled driver retirements and planned timetable expansions so rosters stay smooth.",
            "backfire": "Expand academy recruit waves sharply after rising quarterly overtime sheets and freeze driver recruitment once monthly overtime tallies cool across transit garages.",
            "mismatch": "Evaluate bus operations through mystery-rider safety inspections and grade garage supervisors on mechanical compliance records and route punctuality across corridors.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Law School Admissions Capacity Planning",
        "sentences": [
            "Accredited law schools commit entering class rosters three full years before graduates sit for bar exams and enter firm practice.",
            "Law deans raise admissions sharply off buoyant bar employment bulletins, then slash entering seats steeply after soft placement figures.",
            "Enlarged student classes graduate into cooled legal hiring three summers onward, depressing bar placement stats and spurring deep cuts that starve firms of juniors.",
            "Regional law firms endure acute associate scarcity followed a few seasons onward by glutted cohorts of underemployed graduates.",
        ],
        "generic_stall": "Newly admitted attorney supply is persistently mismatched with regional legal employment openings across graduating cohorts.",
        "remedies": {
            "stabilize": "Widen admissions forecast horizons to five-year legal employment projections and narrow annual class-size revisions to a six-percent corridor.",
            "backfire": "Shift entering class rosters thirty percent each autumn to mirror fresh published bar-association placement statistics with bold tuition cuts.",
            "mismatch": "Verify graduate courtroom readiness through blind clinical simulations and bind law-school accreditation to five-year bar-discipline and client records.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Corporate Sales Territory Quota Resets",
        "sentences": [
            "Enterprise software leaders calibrate regional revenue quotas to guide field account teams over nine-month buying cycles.",
            "Finance committees hike or slash annual territory targets dramatically following closed fiscal-year booking ledgers.",
            "Aggressive targets drive frantic quarter-end discounting that empties sales pipelines, producing weak subsequent bookings that trigger deep quota reductions and sandbagged deals.",
            "Fragile discount spikes repeat alongside sudden regional order droughts across successive corporate fiscal calendars.",
        ],
        "generic_stall": "Regional sales bookings have grown volatile and territory forecasting has lost reliability across fiscal cycles.",
        "remedies": {
            "stabilize": "Widen revenue forecasting across multi-year customer renewal averages and trim territory quota revisions to an eight-percent annual band so field reps plan steadily.",
            "backfire": "Recalibrate regional sales targets steeply each fiscal year based on prior closed ledgers to press trailing field teams toward aggressive quota attainment.",
            "mismatch": "Audit customer deployment health independently and base sales director incentives on twelve-month product retention and verified enterprise usage growth across territories.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Municipal Police Precinct Staffing Shifts",
        "sentences": [
            "Eighteen-month civil-service recruiting and academy training cycles maintain precinct patrol rosters across city neighborhoods.",
            "Public safety boards approve massive recruit cohorts following elevated annual incident summaries, then enact hard hiring freezes once quieter annual logs print.",
            "Oversized academy cohorts enter calm precincts, straining municipal payroll ceilings and triggering hiring pauses that produce severe patrol vacancies two years onward.",
            "Budget-straining roster surpluses repeat alongside prolonged neighborhood patrol shortages across municipal election cycles.",
        ],
        "generic_stall": "Precinct patrol staffing levels are drifting out of balance with neighborhood service calls and municipal payroll ceilings.",
        "remedies": {
            "stabilize": "Maintain continuous modest academy cohorts adjusted incrementally from multi-year officer attrition tables and live weekly dispatch call trends.",
            "backfire": "Expand academy class slots aggressively after elevated annual crime summaries and freeze municipal recruitment right after calm yearly incident logs.",
            "mismatch": "Commission external resident victimization surveys and judge precinct command promotions on evidentiary case reviews and emergency response reliability.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Regulatory Bank Capital Ratio Directives",
        "sentences": [
            "Banking supervisors calibrate counter-cyclical capital floors to keep regional lenders solvent across ordinary credit cycles.",
            "Supervisory panels mandate sharp capital ratio hikes following biennial default filings, then slash capital floors rapidly during economic recoveries.",
            "Late credit tightening strikes mid-downturn and chokes small-business loans, deepening defaults ahead of abrupt easing that fuels loose commercial underwriting years onward.",
            "Regional banking cycles alternate unpredictably with tight credit freezes and overheated commercial lending booms.",
        ],
        "generic_stall": "Commercial credit availability is fluctuating sharply across regional banks and underwriting standards lack steady footing.",
        "remedies": {
            "stabilize": "Extend capital adjustment horizons across five-year credit spreads and phase quarterly ratio steps by quarter points so regional credit stays calm.",
            "backfire": "Enact steep multi-point capital hikes right after biennial loan-loss filings and slash capital floors sharply once regional default tallies subside.",
            "mismatch": "Conduct unannounced collateral-file inspections across regional commercial lenders and base supervisory grades on loan-underwriting integrity and verified borrower asset quality.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Agricultural Extension Subsidy Adjustments",
        "sentences": [
            "Farm ministry boards tune acreage support payments to steady domestic grain output over multi-season planting commitments.",
            "Officials revise crop support rates steeply following national harvest census bulletins published eighteen months past sowing.",
            "Rich tardy payments trigger bumper grain plantings that crush farmgate prices, prompting sharp subsidy cuts that create tight harvests two seasons onward.",
            "Overflowing country silos and sudden retail food-price spikes repeat cyclically across domestic grain markets.",
        ],
        "generic_stall": "Domestic grain acreage and farmgate prices are fluctuating widely despite recurring ministry subsidy revisions.",
        "remedies": {
            "stabilize": "Widen farm support smoothing to four-harvest storage averages and narrow annual acreage-rate adjustments guided by early seed-order volumes.",
            "backfire": "Revise crop support rates aggressively each fiscal cycle to offset the full price gap printed in recent national harvest census bulletins.",
            "mismatch": "Conduct blind grain-grade testing at country elevators and base farm-board pay on verified soil-conservation records and milling quality.",
        },
    },
    # =========================================================================
    # A4_Proxy_Metric_Gaming (8 cases)
    # =========================================================================
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Emergency Room Triage Wait-Time Targets",
        "sentences": [
            "Hospital emergency departments sort incoming trauma patients through rapid bedside nurse assessment and prompt lab orders.",
            "Regional health ministries pegged hospital accreditation funding strictly to logged minutes separating lobby check-in from initial nurse greeting.",
            "Charge supervisors hold arriving ambulance stretchers on exterior ramps before timestamp entry and rush brief greetings that postpone real clinical exams.",
            "Published triage waiting clocks sit under five minutes; undetected sepsis and ambulance offload delays worsen across city hospitals.",
        ],
        "generic_stall": "Emergency department patient outcomes have raised clinical concerns despite reported compliance with regional intake standards.",
        "remedies": {
            "stabilize": "Open unannounced ambulance-ramp arrival audits and widen hospital accreditation scoring to evaluate seventy-two-hour unplanned readmissions and full clinical survival outcomes.",
            "backfire": "Tighten lobby check-in wait ceilings to three minutes and dock monthly ministry stipends for hospitals posting slower average triage greeting clocks.",
            "mismatch": "Assign metered municipal ambulance bays per hospital district with tiered diversion charges for emergency wards exceeding allocated regional fleet capacity.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "High School Graduation Rate Bonuses",
        "sentences": [
            "Public school districts verify high school readiness with graded lab work, algebra exams, and teacher-reviewed writing portfolios.",
            "State education boards linked principal retention contracts and campus grants to four-year on-time diploma completion percentages.",
            "Campus chiefs shift failing seniors into unsupervised click-through credit modules and press department chairs to waive core algebra prerequisites.",
            "Published district diploma shares hit historic peaks; college remedial placements and basic reading shortfalls surge dramatically.",
        ],
        "generic_stall": "Post-secondary preparedness among district graduates is falling noticeably even as administrative completion reports remain elevated.",
        "remedies": {
            "stabilize": "Require externally proctored subject exams for every senior and track first-year college or trade retention in annual principal scorecards.",
            "backfire": "Enforce ninety-five-percent mandatory campus graduation floors and lift annual principal retention stipends based straight on published high-school diploma shares.",
            "mismatch": "Partition district supplemental tutoring budgets into metered per-school accounts carrying tiered internal chargebacks for unbudgeted credit-recovery classroom seats across campuses.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Police Precinct Arrest Clearance Quotas",
        "sentences": [
            "Detective bureaus investigate property and violent offenses using physical evidence collection, witness canvassing, and prosecutable case binders.",
            "City hall linked precinct commander promotions and squad overtime funds sharply to monthly felony clearance ratios.",
            "Supervisors reclassify residential break-ins as minor vandalism off felony books and push detectives toward weak arrests prosecutors dismiss weeks later.",
            "Precinct clearance charts look spotless, yet unrecovered burglaries and dismissed court indictments multiply across neighborhoods.",
        ],
        "generic_stall": "Neighborhood safety confidence and courtroom conviction rates have weakened across municipal detective bureaus.",
        "remedies": {
            "stabilize": "Open independent incident-report audits and widen detective promotion standards to weigh prosecutorial filing acceptance and resident victimization surveys.",
            "backfire": "Enforce steeper monthly clearance quotas across detective squads and cut unit overtime budgets for police divisions posting lower closed-file clearance shares.",
            "mismatch": "Assign metered annual forensic-lab vouchers to individual police precincts with internal budget transfers for detective squads exceeding allocated testing slots.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Public Defender Case-Disposition Tallies",
        "sentences": [
            "County indigent defense offices defend accused citizens through factual field investigations, suppression motions, and jury trial advocacy.",
            "Commissioners shifted defense office funding to flat per-disposition fees rewarding teams closing criminal dockets swiftly.",
            "Contract attorneys press clients toward quick guilty pleas at arraignment, skipping witness canvases and forensic challenges that prolong court calendars.",
            "Annual closed-docket totals soar; wrongful-conviction appeals and ineffective-counsel motions mount steadily across county courts.",
        ],
        "generic_stall": "Indigent defense appellate challenges have risen steadily and courtroom representation standards face mounting judicial scrutiny.",
        "remedies": {
            "stabilize": "Run blind courtroom file reviews by outside bar panels and base contract renewals on full investigation milestones and witness interviews.",
            "backfire": "Boost per-case disposition stipends and penalize indigent defense offices averaging criminal docket durations beyond thirty calendar days across county courts.",
            "mismatch": "Partition county forensic-expert budgets into dedicated per-division accounts with tiered internal approval fees for heavy expert trial usage.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Call Center Claim-Resolution Speed Targets",
        "sentences": [
            "Trained eligibility specialists answer complex retiree pension inquiries across regional state agency telephone desks during normal weekday business hours.",
            "Agency chiefs instituted strict four-minute average handle-time ceilings governing monthly specialist pay differentials.",
            "Clerks disconnect complicated survivor-benefit callers mid-sentence or instruct retirees to place separate phone calls for each form section.",
            "Phone handle-time logs look crisp; frustrated pensioners jam agency phone trunks placing four or five repeat calls per claim.",
        ],
        "generic_stall": "Retiree benefit inquiries are generating mounting complaint volumes and unresolved pension adjustments across state service desks.",
        "remedies": {
            "stabilize": "Track thirty-day repeat-caller rates and audit pension call transcripts randomly so specialist pay rewards complete first-contact benefit accuracy.",
            "backfire": "Tighten permissible call durations to three minutes and dock shift pay for phone specialists posting slower average inquiry clocks.",
            "mismatch": "Allocate metered monthly specialist consulting hours per regional benefits office with tiered surcharges for unscheduled peak overflow call transfers.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Clinical Trial Enrollment Speed Bonuses",
        "sentences": [
            "Contract research clinics screen trial volunteers against strict diagnostic inclusion criteria to protect clean pharmacological evidence.",
            "Drug sponsors instituted generous milestone stipends payable to clinic coordinators filling weekly patient recruitment quotas fastest.",
            "Site recruiters loosen lab cutoffs and coach borderline volunteers on symptom questionnaires to register study subjects before rival clinics.",
            "Enrollment targets finish weeks early; protocol breaches and misclassified cohorts force regulators to reject final trial submissions.",
        ],
        "generic_stall": "Multi-center clinical trial data integrity has degraded and regulatory review panels are flagging widespread screening inconsistencies.",
        "remedies": {
            "stabilize": "Require blinded central laboratory confirmation of patient eligibility and condition clinic milestone fees on clean regulatory inspection outcomes.",
            "backfire": "Boost early-recruitment cash stipends and tighten clinic enrollment windows with steep awards for sites logging brisk weekly volunteer registrations.",
            "mismatch": "Assign metered central-lab assay quotas per trial site with tiered fee adjustments for clinics submitting excessive repeat eligibility screens.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Corporate Internal Audit Finding Quotas",
        "sentences": [
            "Enterprise internal auditors guard corporate balance sheets by probing complex vendor billing, treasury transfers, and subsidiary deals.",
            "Audit chiefs pegged annual analyst advancement and promotion slots to the raw tally of formal control exceptions filed per quarter.",
            "Analysts abandon slow multi-month procurement probes to harvest dozens of minor date-format slips on routine travel receipts.",
            "Quarterly exception tallies double across operating divisions; major vendor kickback schemes pass untouched through annual audit cycles.",
        ],
        "generic_stall": "Corporate financial oversight has missed material control lapses despite high quarterly volumes of documented compliance exceptions.",
        "remedies": {
            "stabilize": "Open blind external risk-committee workpaper inspections and widen promotion evaluations to weigh verified financial loss prevention across every audit division.",
            "backfire": "Enforce higher quarterly finding quotas per auditor and withhold merit raises from analysts filing fewer than fifteen documented exceptions.",
            "mismatch": "Partition corporate forensic-accounting hours into dedicated departmental budgets with internal billing rates for supplemental subsidiary fraud reviews across divisions.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Social Service Job-Placement Stipends",
        "sentences": [
            "Municipal workforce boards guide displaced adults toward durable technical trades through vocational training and employer apprenticeships.",
            "City labor procurement shifted vendor payouts to lump-sum stipends earned upon thirty calendar days on any payroll.",
            "Job contractors abandon technical classes and funnel residents into rotating warehouse temp shifts built to expire at week five.",
            "Official monthly hire tallies jump rapidly; six-month jobless filings and household income instability show zero improvement.",
        ],
        "generic_stall": "Long-term resident earnings and employment durability have stagnated despite strong monthly job-placement figures from municipal contractors.",
        "remedies": {
            "stabilize": "Verify client wage retention at six and twelve months from state payroll filings and base vendor payments on sustained earnings gains.",
            "backfire": "Expand thirty-day placement stipends and cut contract renewals for workforce vendors posting slower initial monthly hire tallies across city wards.",
            "mismatch": "Divide regional employer-training grants into metered contractor vouchers with internal surcharges for agencies claiming supplemental training placement slots.",
        },
    },
    # =========================================================================
    # A5_Commons_Depletion (8 cases)
    # =========================================================================
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Shared Municipal Fleet Maintenance Bay",
        "sentences": [
            "Public works mechanics service municipal dump trucks, snowplows, and utility vans inside one city-wide repair garage.",
            "Budget policy eliminated agency shop invoices, letting parks, water, and building crews book optional vehicle retrofits unbilled.",
            "Agency chiefs schedule early brake rebuilds and cosmetic upgrades during September to claim scarce lift bays before winter snowstorms hit.",
            "Garage spare parts and mechanic labor budgets evaporate by November, sidelining sanitation rigs and winter plows.",
        ],
        "generic_stall": "Municipal fleet availability has fallen sharply and critical utility trucks face long waits for routine mechanical service.",
        "remedies": {
            "stabilize": "Assign dedicated annual mechanic-hour accounts to individual city agencies and lift tiered transfer charges on supplemental fleet rebuild orders.",
            "backfire": "Fund two night garage shifts and enlarge the municipal spare-parts pool so city agencies submit unbilled vehicle upgrade orders freely.",
            "mismatch": "Track spare-parts shelf reserves on monthly fleet ledgers and restore recurring municipal capital appropriations past annual public-works vehicle depreciation.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "University High-Performance Compute Grants",
        "sentences": [
            "Campus scientists perform climate modeling and genomic alignments across a university supercomputing cluster administered by the provost.",
            "Updated campus guidelines ended faculty node billing, allowing every laboratory to submit unlimited batch jobs at zero cost.",
            "Research teams launch wide unpruned parameter sweeps in autumn to secure compute hours while neighboring labs draw down the fiscal budget.",
            "Annual cluster allocations empty four months early, halting doctoral thesis simulations across engineering and medical schools.",
        ],
        "generic_stall": "Campus research computing schedules are slipping behind semester deadlines and faculty labs report widespread simulation delays.",
        "remedies": {
            "stabilize": "Divide annual supercomputer hours into separate faculty accounts and levy escalating grant fees for above-quota laboratory batch submissions.",
            "backfire": "Install twelve supplemental server racks and fold their compute capacity into the open campus pool with unrestricted faculty access.",
            "mismatch": "Audit hardware depreciation reserves quarterly and lift permanent university endowment disbursements past recurring supercomputer maintenance and power bills.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Corporate General Counsel Advisory Pool",
        "sentences": [
            "Multinational manufacturers maintain a headquarters law office handling antitrust defense, regulatory filings, and strategic acquisitions.",
            "Corporate finance folded legal payroll into general overhead, giving regional business divisions unlimited access to staff attorneys.",
            "Regional managers send minor vendor nondisclosure notes and standard warehouse leases to headquarters counsel to avoid hiring outside firms.",
            "Senior attorney hours vanish into clerical markups, starving active patent litigation and federal regulatory inquiries.",
        ],
        "generic_stall": "Central legal advisory responsiveness has deteriorated and high-priority regulatory matters are competing for scarce senior counsel.",
        "remedies": {
            "stabilize": "Assign fixed quarterly attorney-hour budgets to every regional division and collect tiered division fees on supplemental contract markups so managers screen filings.",
            "backfire": "Hire six staff lawyers into the corporate overhead office so business divisions send additional routine warehouse leases and vendor notes centrally.",
            "mismatch": "Inspect unlogged attorney overtime reserves monthly and restore annual corporate legal retainers past chronic multinational litigation and regulatory defense bills.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "State Disaster Contingency Reserve Fund",
        "sentences": [
            "State treasuries set aside a special relief fund supporting rapid municipal rebuilding following hurricanes, floods, and wildfires.",
            "Amended treasury guidelines loosened eligibility verification so county boards could claim reimbursement from the unified state fund.",
            "County supervisors classify ordinary culvert patching and seasonal road erosion as storm damage to tap state money over local property taxes.",
            "State disaster reserves empty during mid-summer, stranding coastal municipalities during major September landfalls.",
        ],
        "generic_stall": "State emergency recovery reserves are running critically low and regional disaster readiness faces serious fiscal uncertainty.",
        "remedies": {
            "stabilize": "Split disaster grants into separate county accounts backed by rising local matching shares on repeat annual storm reimbursement claims.",
            "backfire": "Transfer surplus general-fund cash into the unified state disaster account so counties submit expanding annual storm reimbursement filings.",
            "mismatch": "Publish monthly audited balances of the special principal fund and restore recurring surcharge revenues past yearly disaster claim drains.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Nonprofit Shared Donor Mailing List",
        "sentences": [
            "Federated charities fund neighborhood shelters and clinics via seasonal fundraising mailers addressed to a national supporter directory.",
            "National directors lifted chapter contact ceilings, allowing forty regional affiliates to solicit the supporter roster uncoordinated.",
            "Affiliate offices mail overlapping holiday appeals and urgent matching campaigns to capture gifts before neighboring affiliates reach the same households.",
            "Fatigued donors unsubscribe in droves, collapsing collective contribution yields and leaving regional chapters short of operating funds.",
        ],
        "generic_stall": "Federated fundraising yields have fallen across regional charity chapters and supporter engagement is weakening steadily.",
        "remedies": {
            "stabilize": "Allocate strict annual household contact quotas per affiliate chapter and levy tiered list-access tariffs on supplemental fundraising mailings so donors stay engaged.",
            "backfire": "Purchase a supplemental batch of donor addresses and merge those names into the open national mailing directory for regional affiliate campaigns.",
            "mismatch": "Measure multi-year supporter retention reserves quarterly and lift recurring membership stewardship spending past chronic annual donor attrition across chapters.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Hospital Operating Room Block Scheduling",
        "sentences": [
            "Regional medical centers schedule cardiac, orthopedic, vascular, and trauma operations across twelve hospital surgical theaters.",
            "Hospital bylaws let specialty chairs reserve weekday theater blocks weeks out carrying no release fees or idle-room charges.",
            "Specialty chairs claim entire weekday schedules early to protect clinic convenience, reserving suites even on days lacking booked patients.",
            "Available operating slots vanish for urgent surgical cases as elective wait lists lengthen across hospital specialties.",
        ],
        "generic_stall": "Surgical suite availability has tightened across clinical departments and urgent operating schedules face frequent disruptions.",
        "remedies": {
            "stabilize": "Issue separate monthly theater hours per surgical specialty and bill specialty release charges on reserved surgical suites sitting empty.",
            "backfire": "Open two Saturday operating shifts and merge those supplemental theater slots into the unrestricted hospital surgical reservation board.",
            "mismatch": "Track sterile-processing instrument reserves every week and fund permanent perioperative nursing rosters past chronic weekly hospital surgical suite demand.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Parliamentary Floor Debate Time Allocation",
        "sentences": [
            "National legislatures schedule plenary chamber hours to debate agency appropriations, statutory reforms, and judicial appointments.",
            "Standing orders granted individual lawmakers unlimited floor recognition to deliver constituency speeches and symbolic resolutions.",
            "Backbench factions pack weekday debate calendars with marathon speeches and non-binding motions to capture nightly news airtime over opposing parties.",
            "Available legislative session hours exhaust weeks before adjournment, knocking core tax and infrastructure bills off the calendar.",
        ],
        "generic_stall": "Plenary legislative progress has bogged down and essential annual statutes are slipping past scheduled calendar deadlines.",
        "remedies": {
            "stabilize": "Partition weekly plenary floor minutes into separate caucus allocations and deduct speaking credits on non-binding resolutions or procedural speeches so core bills pass.",
            "backfire": "Lengthen evening chamber sittings by ninety minutes while holding unrestricted floor recognition open for every legislative caucus member across the session.",
            "mismatch": "Inspect committee drafting-counsel reserves every quarter and fund permanent legislative attorneys past recurring annual statutory bill workloads across chamber subcommittees.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Shared Industrial Port Customs Inspection Lane",
        "sentences": [
            "Maritime port commissions operate a fast-track customs gate expediting perishable produce and urgent assembly-line parts.",
            "Trade policy admitted licensed freight brokers into the express lane unpriced, waiving per-manifest screening charges.",
            "Shipping agents steer unverified bulk merchandise into the express gate to dodge standard dock queues at competing importers' expense.",
            "Customs officers bog down in routine paperwork discrepancies, slowing express freight to a crawl and spoiling perishable cargo across terminals.",
        ],
        "generic_stall": "Express maritime freight clearance has slowed severely and regional manufacturers report recurring port delivery delays.",
        "remedies": {
            "stabilize": "Issue metered monthly express-gate passes per customs broker and collect escalating inspection tariffs on supplemental cargo container manifests.",
            "backfire": "Convert one neighboring general dock lane into an open unpriced express gate accepting every broker manifest without access fees.",
            "mismatch": "Track agricultural inspection staffing margins monthly and hire permanent port inspectors past rising annual freight container volume across docks.",
        },
    },
    # =========================================================================
    # A6_Buffer_Cliff_Collapse (8 cases)
    # =========================================================================
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Municipal Pension Funding Reserve Erosion",
        "sentences": [
            "City retirement boards accumulate invested actuarial equity over decades to honor retiree pensions during lean tax years.",
            "Successive councils skipped annual employer deposits and enriched benefit formulas to close municipal union talks painlessly.",
            "Invested surplus equity covered annual payout deficits through twelve budgets; property tax rates looked unchanged and monthly pension checks arrived on time.",
            "Depleted equity plunges municipal treasuries into abrupt cash default, forcing steep tax hikes and neighborhood library closures.",
        ],
        "generic_stall": "Long-term municipal retirement obligations have become unstable and city fiscal planning faces sudden severe stress.",
        "remedies": {
            "stabilize": "Publish quarterly audited pension net-asset coverage ratios and raise dedicated municipal contribution schedules past yearly retirement benefit accruals so corpus recovers.",
            "backfire": "Skip external actuarial valuation reviews and rely on punctual monthly pension check runs to keep municipal property tax rates unchanged.",
            "mismatch": "Sequence municipal treasury budget certification ahead of union ratification and enforce thirty-day automatic release timers on stalled labor contract drafts.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "University Deferred Facility Maintenance Backlog",
        "sentences": [
            "State universities construct steam tunnels, slate roofs, and laboratory chillers carrying deep structural durability margins.",
            "Trustees diverted annual physical-plant upkeep budgets toward visible campus plazas and trimmed preventative boiler overhauls.",
            "Heavy piping and aging boilers endured ten seasons of unlogged rust; classrooms felt comfortable and annual operating statements balanced.",
            "An ordinary winter freeze bursts corroded mains and breaks three campus chillers together, shuttering twelve science halls.",
        ],
        "generic_stall": "Campus physical-plant reliability has deteriorated sharply and building operations face unexpected mechanical disruptions.",
        "remedies": {
            "stabilize": "Schedule annual ultrasonic pipe and roof wear scans and restore dedicated maintenance appropriations past yearly campus structural depreciation.",
            "backfire": "Defer third-party engineering wear inspections and cite healthy classroom occupancy figures so capital budgets stay directed toward visible campus plazas.",
            "mismatch": "Sequence engineering renovation clearance ahead of trustee funding votes with automatic thirty-day hold expirations on delayed campus capital project approvals.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Senior Nursing Staff Goodwill Burnout",
        "sentences": [
            "Community hospitals depend on seasoned charge nurses whose clinical judgment anchors intensive-care wards through winter flu surges.",
            "Hospital executives froze nurse recruiting following a reimbursement cut and opened extra critical-care beds under voluntary shift coverage.",
            "Veteran clinicians covered unpaid double shifts and skipped meal breaks over eighteen months; ward infection charts looked green and patient ratings shone.",
            "Burned-out senior nurses submit coordinated resignations inside three weeks, shutting half the hospital intensive-care beds.",
        ],
        "generic_stall": "Intensive-care ward operations have encountered abrupt clinical disruption and sustained staffing stability is in jeopardy.",
        "remedies": {
            "stabilize": "Monitor nurse overtime hours and fatigue scores monthly and fund permanent ward staffing rosters covering chronic intensive-care demand across shifts.",
            "backfire": "Suppress clinical nurse burnout surveys and use green ward infection dashboards to justify keeping hospital nursing hiring budgets frozen indefinitely.",
            "mismatch": "Sequence charge-nurse clinical sign-off ahead of ward roster publication with automatic escalation triggers clearing stalled hospital nursing staffing schedules.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Law Firm Pro Bono Associate Bench",
        "sentences": [
            "Commercial litigation firms sustain deep junior associate benches whose flexible evening hours cushion sudden trial preparation spikes.",
            "Managing partners raised annual billable minimums and trimmed paralegal hires to lift quarterly partner profit distributions.",
            "Junior litigators sacrificed weekends and vacation leave over two full years; client filing calendars ran crisp and realization figures remained elevated.",
            "Mid-level associates depart in a sudden cluster after winter bonuses, stranding complex multi-district trials days ahead of jury selection.",
        ],
        "generic_stall": "Litigation team continuity has fractured unexpectedly and scheduled client trial preparations face severe staffing gaps.",
        "remedies": {
            "stabilize": "Measure unbilled weekend attorney hours and associate attrition signals monthly and hire permanent paralegal staff covering recurring trial volume.",
            "backfire": "Cancel semi-annual associate workload pulse surveys and lean on spotless client filing records to preserve existing partner equity leverage ratios.",
            "mismatch": "Sequence practice-chair litigation sign-off ahead of new client case intake with timed automatic hold releases on stalled partner approvals.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "County Bridge Inspection Structural Margin",
        "sentences": [
            "Highway engineers specify thick carbon-steel girder flanges on county river bridges to endure road-salt corrosion over multi-decade lifespans.",
            "County boards cut girder-repainting and deck-sealing funds repeatedly to pay for fresh asphalt overlays ahead of local elections.",
            "Generous metal thickness endured progressive salt rust over fifteen winters; heavy freight rolled across unblemished pavement without vibration.",
            "Corrosion finally pierces load-bearing gusset plates, forcing immediate closure of three river spans and snarling regional freight.",
        ],
        "generic_stall": "Regional bridge infrastructure integrity has fallen sharply and critical highway river crossings face unexpected load restrictions.",
        "remedies": {
            "stabilize": "Measure residual steel girder thickness with scheduled ultrasonic gauges and dedicate recurring fuel-tax allocations past annual county bridge corrosion wear.",
            "backfire": "Trim steel-thickness testing schedules and count on smooth asphalt ride scores so county road funds stay directed toward visible surface repaving.",
            "mismatch": "Sequence structural bridge engineering review ahead of highway contract award with automatic thirty-day hold timers on delayed county procurement approvals.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Nonprofit Unrestricted Endowment Drawdown",
        "sentences": [
            "Community foundations back neighborhood shelters and food pantries using investment income generated by an unrestricted legacy endowment.",
            "Foundation trustees expanded annual charity grant pledges despite corporate sponsorships sliding steadily across six fiscal years.",
            "Draws against core endowment principal covered yearly operating deficits; shelter meal totals thrived and donor newsletters glowed.",
            "Depleted unrestricted principal forces abrupt cancellation of autumn shelter grants, shuttering twelve local aid programs at once.",
        ],
        "generic_stall": "Foundation grantmaking stability has been undermined and essential community aid programs face sudden funding disruptions.",
        "remedies": {
            "stabilize": "Report inflation-adjusted endowment principal monthly to trustees and trim recurring program grants inside verified annual community fundraising inflows.",
            "backfire": "Omit separate principal-drawdown footnotes in board packets and highlight thriving annual meal counts so trustees sustain expanded grant pledges.",
            "mismatch": "Sequence finance endowment certification ahead of community grant announcements with automatic thirty-day lock releases on held charitable foundation awards.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Public Library Collection Acquisition Reserve",
        "sentences": [
            "Metropolitan library networks stock back-room vaults with duplicate reference volumes and archival media supporting twenty neighborhood branches.",
            "City council halved annual book-replacement outlays and protected lobby hours alongside digital kiosk displays.",
            "Vault duplicates replaced worn-out and missing books across five fiscal years; branch checkouts ran brisk and patron ratings remained favorable.",
            "Emptied replacement stacks strip shelves thin across twenty city branches at once, forcing abrupt cuts to school research hours.",
        ],
        "generic_stall": "Neighborhood library material availability has declined sharply and branch research services are encountering sudden inventory gaps.",
        "remedies": {
            "stabilize": "Audit physical back-room vault counts every quarter and boost permanent acquisition appropriations past annual municipal book wear so shelves stay stocked.",
            "backfire": "Suspend back-room vault audits and follow brisk front-desk circulation tallies so replacement funds stay directed toward visible lobby digital kiosk displays.",
            "mismatch": "Sequence municipal library catalog review ahead of vendor purchase orders with automatic timed hold expirations on delayed city branch book requisitions.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Trade Union Strike-Fund Reserve Drain",
        "sentences": [
            "Industrial labor federations build segregated strike treasuries over years of dues levies to back members during contract impasses.",
            "Union officers tapped strike-fund interest and reserve certificates to cover expanding headquarters payroll and conference travel.",
            "Unchanged membership dues and peaceful interim renewals masked five years of net treasury drain; convention financial packets looked reassuring.",
            "During a major factory contract dispute, local chapters uncover an empty war chest unable to pay one week of picket stipends.",
        ],
        "generic_stall": "Federation financial readiness has weakened severely and labor bargaining leverage faces abrupt institutional strain.",
        "remedies": {
            "stabilize": "Publish segregated monthly strike-treasury liquidity audits to local chapters and trim headquarters payroll safely under recurring operating union dues.",
            "backfire": "Fold strike-fund balances into general convention financial summaries and presume unchanged membership dues justify ongoing headquarters payroll growth.",
            "mismatch": "Sequence local chapter ballot ratification ahead of federation lockouts with automatic forty-eight-hour release timers on held labor bargaining notices.",
        },
    },
    # =========================================================================
    # A7_Circular_Deadlock (8 cases)
    # =========================================================================
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Tri-Agency Waterfront Development Permitting",
        "sentences": [
            "Urban port projects secure building clearance sequentially across municipal zoning boards, maritime port commissioners, and state coastal panels.",
            "Updated interagency memos prohibited any office from releasing provisional permits until sister agencies stamped final clearance.",
            "City zoning wants port environmental clearance, port commissioners want a state coastal easement, and state boards expect stamped city zoning.",
            "Not a single waterfront building permit issues over fourteen stagnant months, stranding port contractors and idling crane crews.",
        ],
        "generic_stall": "Waterfront redevelopment approvals have ground to a standstill and permitted construction projects remain stalled across regional offices.",
        "remedies": {
            "stabilize": "Begin with municipal zoning clearance and enforce forty-day expiration triggers releasing port and coastal holds so waterfront construction permits move.",
            "backfire": "Move interagency comment deadlines ninety days outward and staff liaison desks so regional bureaus inspect concurrent waterfront stipulations more thoroughly.",
            "mismatch": "Set regional review ceilings for coastal bureaus and empower strained municipal zoning offices to defer minor commercial variances on site during surges.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Corporate Merger Antitrust & Financing Sign-Off",
        "sentences": [
            "Cross-border industrial mergers close smoothly once bank syndicates, competition bureaus, and shareholder trustees sign commitments in order.",
            "Jittery debt markets led every closing party to insert reciprocal hold clauses halting formal execution.",
            "Lead lenders tie binding debt papers to competition clearance, regulators verify confirmed bank funding, and trustees demand signed lender covenants.",
            "Merger closing halts dead over three quarters; standby commitment fees drain corporate treasuries.",
        ],
        "generic_stall": "Cross-border acquisition closing schedules have stalled indefinitely and transaction counterparties cannot finalize binding merger documents.",
        "remedies": {
            "stabilize": "Release conditional bank commitment letters first inside a binding closing order backed by thirty-day sunset triggers clearing stalled cross-party covenants.",
            "backfire": "Move merger closing deadlines out two quarters and retain supplementary advisory panels so counterparties harmonize concurrent closing stipulations together.",
            "mismatch": "Hold cross-regional antitrust transfers inside staff headroom and allow strained competition offices to defer non-urgent corporate merger filings on site.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Hospital Credentialing & Insurer Panel Enrollment",
        "sentences": [
            "Newly recruited physicians begin clinic rotations once hospital privilege boards, insurer networks, and malpractice carriers grant clearance.",
            "Risk-management revisions tightened intake checklists across three institutions so none grants provisional admission to uncredentialed applicants.",
            "Hospital privilege committees check active insurer panel standing, insurers verify hospital admitting privileges, and malpractice underwriters expect clearance letters covering the pair.",
            "Hired surgical specialists draw base payroll idly over months; neighborhood clinics turn waiting patients away.",
        ],
        "generic_stall": "Newly recruited medical specialists cannot begin clinic rotations and onboarding timelines across hospital networks have frozen.",
        "remedies": {
            "stabilize": "Grant provisional hospital admitting privileges ahead of panel review and enforce thirty-day automatic insurer activation triggers so recruited doctors begin clinic rotations.",
            "backfire": "Allow six-month credentialing verification periods and staff additional clerical coordinators to monitor parallel verification packets across regional hospital credentialing boards.",
            "mismatch": "Set regional clinic transfer ceilings and empower strained medical credentialing bureaus to defer routine provider renewal files on site during peaks.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "International Extradition & Mutual Legal Assistance",
        "sentences": [
            "Bilateral justice ministries pursue cross-border fraud cases by exchanging certified bank dossiers and executing judicial extradition orders.",
            "Amended treaty protocols stopped either ministry from transmitting sealed records or signing warrants ahead of reciprocal foreign court action.",
            "Country A seals key witness affidavits to compel a Country B extradition warrant, yet Country B judges demand those affidavits to sign extradition.",
            "Cross-border fraud indictments sit stalled past statutory prosecution deadlines, letting indicted executives avoid trial.",
        ],
        "generic_stall": "Bilateral criminal enforcement requests have come to a halt and cross-border fraud prosecutions are stalling prior to trial.",
        "remedies": {
            "stabilize": "Transmit redacted bank affidavits first under a binding treaty schedule backed by sixty-day judicial release overrides whenever partner ministries stall.",
            "backfire": "Double statutory treaty reply periods and convene joint diplomatic task forces to negotiate simultaneous reciprocal court certifications across both capitals.",
            "mismatch": "Set extradition reassignment ceilings across regional prosecution desks and let overloaded international criminal units defer minor mutual inquiries on site.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Municipal Affordable Housing Tax-Credit Closing",
        "sentences": [
            "Urban housing projects assemble capital stacks combining state tax credits, commercial construction debt, and municipal land deeds.",
            "Tighter public-audit protocols obliged every capital partner to confirm finalized execution by remaining partners with no conditional waivers.",
            "State housing officers check closed construction debt, commercial banks demand recorded city land deeds, and city attorneys verify certified equity.",
            "Approved apartment complexes remain vacant gravel lots over two full years; building costs climb past budget.",
        ],
        "generic_stall": "Approved affordable housing developments remain unbuilt and municipal capital closings have stalled across financing partners.",
        "remedies": {
            "stabilize": "Record conditional municipal land deeds first and shorten partner escrow release windows to forty-five days so approved apartment construction begins.",
            "backfire": "Roll state tax-credit reservation terms forward twelve months and hire municipal escrow officers to monitor parallel partner closing checklists.",
            "mismatch": "Set regional underwriting ceilings and authorize busy municipal housing desks to pause non-essential commercial property transfers on site during peak backlogs.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "University Joint-Degree Accreditation Review",
        "sentences": [
            "Partner universities launch dual-degree curricula through coordinated votes across campus faculty senates and national education ministries.",
            "Revised governance charters kept faculty senates and ministries from approving course catalogs ahead of finalized partner budget seals.",
            "Northern Senate wants Southern Campus budget passage, Southern Campus wants a ministry charter, and ministry staff want dual campus seals.",
            "Joint degree catalogs stall indefinitely; admitted fellows and corporate research donors withdraw their support.",
        ],
        "generic_stall": "Inter-university dual-degree launches have frozen indefinitely and academic senate approvals cannot reach completion.",
        "remedies": {
            "stabilize": "Ratify core university syllabi first under a numbered charter sequence with sixty-day provisional ministry rules overriding stalled campus ballots.",
            "backfire": "Grant two extra academic review semesters and appoint supplemental campus registrars to oversee simultaneous governance ballots across partner universities.",
            "mismatch": "Set cross-campus course transfer ceilings and authorize strained faculty senates to defer elective curriculum reviews on site during peak terms.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Union-Management Job Classification Arbitration",
        "sentences": [
            "Regional transit systems update operator and mechanic rosters biennially via linked wage schedules, route bids, and union ratification.",
            "Bargaining disputes hardened agency protocols so dispatch, payroll, and union stewards kept drafts sealed ahead of peer ratification.",
            "Dispatch wants finalized wage tables, payroll wants posted shift blocks, and stewards want open route bids to sign shift schedules.",
            "Bus garages operate obsolete schedules over eleven stalled months; zero labor reclassifications complete.",
        ],
        "generic_stall": "Transit workforce reclassification talks have frozen completely and updated operational rosters cannot be implemented.",
        "remedies": {
            "stabilize": "Publish baseline shift schedules first under a binding arbitration order with fourteen-day escalation triggers clearing stalled departmental holds so bids resume.",
            "backfire": "Add six months of bargaining grace and appoint neutral labor observers to oversee concurrent departmental sign-off committees across transit garages.",
            "mismatch": "Set garage-level route transfer limits and empower strained transit depots to trim low-ridership branch runs on site during operator shortages.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Defense Subcontractor Export-License Chain",
        "sentences": [
            "Allied aerospace factories integrate foreign avionics suites cleared across export licensing desks, prime assemblers, and allied defense ministries.",
            "Revised security directives mandated completed authorization stamps across every office with no provisional exemptions.",
            "Prime assemblers hold warranty papers for export permits, customs bureaus check buyer end-user forms, and allied ministries demand prime warranty release.",
            "Completed aircraft remain parked on factory aprons over nine quiet months; not a single airframe clears delivery.",
        ],
        "generic_stall": "Allied aerospace component clearances have stalled on factory floors and scheduled aircraft deliveries remain halted.",
        "remedies": {
            "stabilize": "Issue conditional buyer end-user forms first under a sequential clearance order with thirty-day ministry overrides unlocking stalled subcontractor defense clearances.",
            "backfire": "Keep export-license folders active twelve months longer and assign supplemental compliance clerks to track concurrent multinational paperwork across partner offices.",
            "mismatch": "Set plant assembly transfer ceilings and authorize overloaded export licensing desks to pause routine spare-part licenses on site during surges.",
        },
    },
    # =========================================================================
    # A8_Cascading_Spillover (8 cases)
    # =========================================================================
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "County Trial Court Docket Reassignment",
        "sentences": [
            "Neighboring county courthouses hear felony indictments within the state judicial circuit operating near full courtroom occupancy.",
            "Two sudden judicial retirements closed the Harbor County criminal bench, transferring its entire open felony calendar to Cedar County.",
            "Pushed past statutory speedy-trial caps, Cedar judges invoked transfer mandates sending excess indictments to Maple County and Oak County benches.",
            "Six weeks on, criminal trial calendars in every circuit courthouse enter prolonged postponement.",
        ],
        "generic_stall": "Criminal trial calendars across the state judicial circuit are missing statutory deadlines and courtroom schedules face broad disruption.",
        "remedies": {
            "stabilize": "Enact incoming felony transfer ceilings for county benches and widen civil-trial deferral authority during judicial vacancies so adjoining districts survive.",
            "backfire": "Strip inter-county docket transfer ceilings and enforce blanket felony reassignment from closed districts to active neighboring courtrooms across the circuit.",
            "mismatch": "Extend ten-day cooling pauses on pretrial motions and shift attorney fee awards to final merits judgments so retaliatory discovery filings shrink.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Regional Emergency Shelter Overflow Transfers",
        "sentences": [
            "Municipal overnight shelters spaced across eight city boroughs fill ninety percent of beds during bitter January freezes.",
            "A ruptured steam boiler shut Northside Shelter at sunset, prompting city dispatchers to bus displaced residents to Riverbend Annex.",
            "Riverbend breached fire-code bed ceilings shortly after arrival, sending emergency vans to Eastgate and Pinehurst shelters in turn.",
            "Well before midnight, capacity lockouts close every overnight shelter across the metropolitan housing network.",
        ],
        "generic_stall": "Overnight municipal shelter operations are encountering acute capacity breaches across multiple metropolitan boroughs.",
        "remedies": {
            "stabilize": "Tighten incoming shuttle caps per annex to fire-code headroom and open temporary school gymnasium warming halls beside closed borough shelters.",
            "backfire": "Waive borough bed occupancy limits on freezing nights and dispatch every displaced shelter shuttle straight to the next open municipal annex.",
            "mismatch": "Enact tiered verification hurdles and cooling intervals on special emergency housing waivers so unvetted placements do not multiply repeat evictions.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Hospital Emergency Department Ambulance Diversion",
        "sentences": [
            "Metropolitan trauma centers balance regional ambulance arrivals through busy shifts with lean stretcher availability.",
            "Sudden nurse callouts put Flagship General on diversion, directing incoming ambulance squads across town to Mercy Community.",
            "Heavy squad arrivals packed Mercy hallways inside an hour, flipping Mercy diversion beacons and directing excess traffic toward St. Jude and Parkview hospitals.",
            "One busy shift places the metropolitan corridor of acute trauma rooms under simultaneous lockout.",
        ],
        "generic_stall": "Metropolitan emergency ambulance routing has become strained and acute-care arrival times are lengthening across regional hospitals.",
        "remedies": {
            "stabilize": "Drop blanket hospital diversion authority and open adjacent urgent-care triage clinics so strained trauma rooms defer minor visits safely on site.",
            "backfire": "Enforce automatic ambulance rerouting toward neighboring community hospitals once flagship stretcher occupancy crosses ninety-five percent during busy evening hospital shifts.",
            "mismatch": "Institute supervisory sign-off hurdles and diminishing incentive payouts on repeat urgent transfer declarations across metropolitan hospital emergency clinical units.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "State Unemployment Call-Center Routing",
        "sentences": [
            "Regional labor call centers answer unemployment benefit inquiries statewide carrying heavy weekday agent call volume.",
            "An ice storm knocked power out at the Alpine center, forwarding northern claimant phone trunks to Capital center lines.",
            "Capital hold durations breached statutory limits shortly after switchover, tripping relays that dumped swelling call volume onto Midlands and Coastal desks.",
            "Statewide telephone benefit intake collapses completely, disconnecting thousands of unemployed workers across all four centers.",
        ],
        "generic_stall": "Statewide unemployment telephone queues are experiencing widespread call drops and regional claimant service has degraded sharply.",
        "remedies": {
            "stabilize": "Enforce inter-center call-forwarding ceilings and move Alpine claimants to scheduled callback queues so surviving regional hubs keep answering.",
            "backfire": "Remove regional trunk forwarding caps and activate blanket call rollover from dark offices straight to active state call centers.",
            "mismatch": "Add tiered claimant verification hurdles and mandatory cooling windows on repeat expedited benefit appeals to curb escalating dispute volumes.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Airspace Sector Controller Hand-Off Overload",
        "sentences": [
            "Regional civil aviation control centers guide commercial jets through contiguous radar sectors staffed tightly during evening departure banks.",
            "Sudden flu absences closed the Atlantic radar sector, collapsing active eastern aircraft tracks onto Piedmont controller consoles.",
            "Saturated radio frequencies pushed Piedmont past safe aircraft limits, forcing urgent boundary hand-offs to Appalachian and Midwest radar desks.",
            "Adjoining civil aviation regions issue simultaneous ground stops halting commercial airline departures nationwide.",
        ],
        "generic_stall": "En-route regional air traffic control sectors are facing acute controller workload spikes and widespread commercial flight delays.",
        "remedies": {
            "stabilize": "Tighten cross-sector hand-off ceilings and activate origin departure metering for commercial jets scheduled across understaffed Atlantic airspace so neighboring desks survive.",
            "backfire": "Expand sector-consolidation rules so neighboring radar consoles promptly assume active flight strips from understaffed adjoining regional civil airspace sectors.",
            "mismatch": "Enact rising departure-slot penalties and mandatory scheduling pauses to restrain competitive airline timetable padding during peak evening commercial departure banks.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Child Protective Investigation District Transfers",
        "sentences": [
            "Five county social-service bureaus investigate child welfare hotline referrals carrying heavy investigator caseloads across metropolitan neighborhoods.",
            "Sudden caseworker resignations put Metro Bureau on intake freeze, transferring urban hotline referrals directly to Oakridge investigative teams.",
            "Incoming urban caseloads pushed Oakridge investigators past legal response deadlines rapidly, transferring extra referrals toward Brookside and Hillcrest counties.",
            "Regional child welfare bureaus enter crisis triage in succession, suspending routine preventive family visits across the state.",
        ],
        "generic_stall": "Regional child protective investigation timeliness has degraded sharply across county bureaus and statewide hotline response is strained.",
        "remedies": {
            "stabilize": "Set county referral transfer caps and allow strained Metro offices to defer routine administrative home reviews during staffing shortages.",
            "backfire": "Lift cross-county transfer limits and send incoming hotline assignments from frozen urban desks straight to surviving suburban county bureaus.",
            "mismatch": "Introduce tiered supervisor verification steps and cooling periods on repeat retaliatory custody complaints to curb escalating county hotline filings.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Regional Blood Bank Supply Reallocation",
        "sentences": [
            "Regional transfusion depots supply cross-matched surgical blood units to hospital networks off lean weekly cold-room stocks.",
            "A freezer alarm quarantined Lakeside Depot inventory, redirecting northern hospital surgery requisitions to Midtown Depot.",
            "Double surgical demand drained Midtown below safety stock by dawn, sending urgent hospital orders to Highland and Bayview depots.",
            "Elective surgical schedules freeze across member hospital networks inside the regional blood cooperative before Friday.",
        ],
        "generic_stall": "Regional transfusion inventory levels have dropped precipitously and hospital surgical schedules face widespread disruption.",
        "remedies": {
            "stabilize": "Tighten inter-depot shipment caps to safe headroom and instruct northern hospitals to postpone elective operations during freezer recovery so stocks survive.",
            "backfire": "Lift inter-depot shipment limits and mandate blanket surgical order fulfillment from surviving blood banks during any regional depot refrigeration quarantine.",
            "mismatch": "Institute progressive ordering surcharges and forty-eight-hour allocation pauses to restrain speculative hospital hoarding during tight regional surgical blood supply weeks.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Municipal Sanitation Route Consolidation",
        "sentences": [
            "Public works crews gather residential refuse across six adjoining city wards using packer trucks running long shift hours.",
            "Hydraulic hose failures idled half the Elmwood Ward fleet, leading dispatchers to assign Elmwood pickup maps to Chestnut crews.",
            "Extended shifts left Chestnut alleys half-cleared at dark, handing uncollected tonnage to Sycamore and Linden trucks over following mornings.",
            "Uncollected household refuse stacks along curbsides across every municipal ward before Friday evening.",
        ],
        "generic_stall": "Residential refuse collection schedules have fallen behind across multiple city wards and municipal sanitation operations face broad disruption.",
        "remedies": {
            "stabilize": "Cap cross-ward truck reassignments and suspend yard-waste pickups in Elmwood Ward so neighboring residential refuse routes stay intact.",
            "backfire": "Enforce blanket route absorption by neighboring ward sanitation crews during hydraulic breakdowns across municipal refuse packer truck fleets.",
            "mismatch": "Enact graduated tipping-fee tiers and mandatory inspection intervals to restrain retaliatory illegal dumping at adjoining municipal waste transfer stations.",
        },
    },
]
