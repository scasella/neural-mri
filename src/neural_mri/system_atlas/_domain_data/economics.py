"""Economics & Finance (Discovery Domain 3) — 64 individually crafted native-mechanics cases."""

from __future__ import annotations

from typing import Any

DOMAIN_MENU: list[str] = [
    "Impose progressive price collars, collateral haircut floors, and mandatory trading pauses to dampen rapid position liquidations.",
    "Pace trade intake and batch settlement queues so clearing engines finish open instructions rather than reprocessing failures.",
    "Scale policy rate and pricing moves in smaller steps using leading order data rather than lagged indices.",
    "Verify borrower solvency and asset quality through independent audits instead of rewarding single headline volume ratios.",
    "Assign binding institution-level drawing quotas and tiered usage fees across shared liquidity and underwriting facilities.",
    "Track underlying cash reserves directly and close structural funding deficits while surface market quotes remain calm.",
    "Enforce ordered net settlement priorities and timed collateral release to unwind mutually blocked counterparty obligations.",
    "Quarantine distressed desks behind strict loss transfer caps and orderly wind-downs to shield neighboring institutions.",
]

CASES: list[dict[str, Any]] = [
    # =========================================================================
    # A1_Autocatalytic_Runaway (8 cases; mismatch = A2)
    # =========================================================================
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Prime Brokerage Margin Liquidation Desk",
        "sentences": [
            "A prime brokerage collateral desk values leveraged hedge-fund equity books against daily haircut tables during quiet equity sessions.",
            "An unexpected industrial earnings warning cuts a widely held conglomerate stock sharply prior to midday bell.",
            "Margin notices force levered funds to dump large equity blocks across shallow afternoon bids, marking identical pledged shares down across peer prime accounts.",
            "Fresh valuation shortfalls trigger heavier mandatory equity liquidations as closing auctions wipe out much of the manufacturer's market capitalization.",
        ],
        "generic_stall": "Prime brokerage collateral desks experience disorderly valuation drops and disrupted client settlement across leveraged accounts.",
        "remedies": {
            "stabilize": "Lengthen intraday margin curing windows to forty-eight hours, post stepped equity price collars, and accept pledged Treasury bills during steep afternoon drops.",
            "backfire": "Shorten intraday margin curing windows to fifteen minutes, activate market-order liquidation sales, and mandate immediate equity disposal during steep afternoon valuation drops.",
            "mismatch": "Schedule outgoing client trade allocations into five-minute clearing waves, lock matched collateral baskets, and batch prime equity postings during busy afternoon market turnover.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Pegged Stablecoin Redemption Vault",
        "sentences": [
            "Reserve custodians back a dollar-pegged digital payment token using short-maturity Treasury bills and commercial bank deposit balances.",
            "Rumors surrounding an impaired commercial-paper issuer prompt institutional market makers to redeem substantial token holdings at dawn.",
            "Unloading Treasury bills across stressed bond dealers widens secondary token discounts, persuading wary corporate treasurers to pull cash out ahead of deeper reserve markdowns.",
            "Redemption volume climbs tenfold through the afternoon, draining vault cash and pushing secondary exchange quotes far under par.",
        ],
        "generic_stall": "Secondary trading venues report wide quote dispersion and strained redemption execution around the dollar-pegged token vault.",
        "remedies": {
            "stabilize": "Open daily token redemption queues with progressive exit fees while parking vault liquidity inside central bank reserve accounts to temper panic Treasury sales.",
            "backfire": "Guarantee instant same-hour token redemptions with zero exit fees while liquidating vault Treasury bills across stressed bond dealers to prove immediate cash payout.",
            "mismatch": "Throttle concurrent wallet redemption requests with upfront bank-account validation while routing bounced wire tickets into separate remediation queues to protect settlement clerks.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Commercial Bank Wholesale Deposit Franchise",
        "sentences": [
            "A regional commercial lender finances corporate term loans using uninsured payroll checking balances deposited by local software and manufacturing treasurers.",
            "Steeper sovereign benchmark yields leave the lender's long-dated government bond portfolio carrying heavy unrealized paper markdowns.",
            "Early corporate outgoing wires compel treasury desks to sell underwater bonds and crystallize equity losses, alerting cautious depositors to yank balances out fast.",
            "Digital wire outflows strip away two-fifths of commercial deposits inside one trading day, shuttering the regional bank before morning clearing reopens.",
        ],
        "generic_stall": "Wholesale treasury desks face erratic overnight deposit flows and heightened funding pressure across regional banking accounts.",
        "remedies": {
            "stabilize": "Require thirty-day withdrawal notice terms on uninsured business accounts, hedge long Treasury duration, and pre-pledge central bank borrowing lines during early deposit exits.",
            "backfire": "Lift daily wire ceilings on uninsured business accounts, auction underwater Treasury portfolios at live bids, and honor instant cash wires during early deposit exits.",
            "mismatch": "Batch wholesale corporate wire confirmations into hourly clearing windows, filter duplicate payment instructions, and separate foreign trade transfers during busy payroll mornings.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Volatility-Targeted Equity Allocation Funds",
        "sentences": [
            "Systematic multi-asset portfolios adjust global equity exposure every Friday to anchor realized portfolio dispersion near an established annual risk target.",
            "Surprise tariff headlines jolt index futures and double five-day realized price dispersion across industrial and consumer stock benchmarks.",
            "Quantitative rules compel dozens of risk-parity portfolios to shed stock futures together, widening intraday price swings and compelling even deeper programmatic sales.",
            "Formulaic institutional liquidation overwhelms market-maker inventories and turns a modest trade announcement into a sweeping stock market rout.",
        ],
        "generic_stall": "Institutional multi-asset desks confront abrupt equity rebalancing flows and impaired market depth across benchmark futures.",
        "remedies": {
            "stabilize": "Raise minimum equity floor weights, extend dispersion lookback horizons to six full months, and spread portfolio trims across ten sessions to temper formulaic liquidation.",
            "backfire": "Drop minimum equity floor weights, shorten dispersion lookback horizons to two hours, and execute full portfolio trims inside one session to enforce risk compliance.",
            "mismatch": "Limit algorithmic child-order slicing rates, batch institutional stock fills inside periodic midpoint auctions, and throttle rapid quote cancellations across equity exchange gateways.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Indexed Wage-Price Currency Economy",
        "sentences": [
            "Domestic food retailers and manufacturing labor federations negotiate annual salary contracts tied to consumer staple price baskets.",
            "A severe grain harvest failure doubles imported flour bills and lifts monthly urban household living costs sharply.",
            "Statutory monthly payroll indexing injects larger cash paychecks straight into corner shops, prompting grocers to mark retail shelf tags higher ahead of next-month pay.",
            "Households spend local currency upon receipt, cash turnover accelerates, and domestic purchasing power evaporates across retail commerce.",
        ],
        "generic_stall": "Domestic retail markets experience erratic shelf repricing and strained household purchasing power across urban districts.",
        "remedies": {
            "stabilize": "Extend labor salary contracts to forward twelve-month inflation targets and raise real savings deposit rates so retail repricing decouples from monthly payroll jumps.",
            "backfire": "Shorten statutory wage indexing to biweekly payroll cycles and disburse instant cost-of-living cash stipends so household paychecks chase rising weekly shelf tags.",
            "mismatch": "Consolidate municipal retail sales-tax filings into quarterly collection waves and screen merchant declarations upfront so revenue offices clear clean business remittances.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Open-End Commercial Real Estate Fund",
        "sentences": [
            "A private property trust holds downtown office towers and suburban logistics parks while giving pension investors quarterly redemption windows.",
            "Rising remote-work lease vacancies push institutional withdrawal requests far past the property trust's five-percent cash reserve.",
            "Fund managers auction premier warehouses at steep discounts for quick cash, prompting appraisers to write down surviving towers and convincing cautious pension trustees to redeem.",
            "Queued redemption claims surpass a majority of trust equity, halting distributions and depressing metropolitan commercial building valuations.",
        ],
        "generic_stall": "Commercial property fund administrators report mounting redemption pressure and unsettled valuation marks across institutional investor accounts.",
        "remedies": {
            "stabilize": "Extend investor lockup periods to match building lease durations and hold quarterly cash payouts inside net rental inflows to protect commercial property appraisals.",
            "backfire": "Shorten investor exit intervals to monthly cash redemptions and run immediate discount auctions on prime logistics parks to pay departing pension clients early.",
            "mismatch": "Standardize quarterly property appraisal checklists and limit concurrent deed escrows per closing cycle so title offices finish active building transfers cleanly.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Short-Term Sovereign Debt Rollover Treasury",
        "sentences": [
            "A national debt office refinances maturing ninety-day treasury bills smoothly across domestic commercial banks and pension desks during balanced fiscal years.",
            "A widening budget shortfall prompts primary government bond dealers to bid two percentage points higher at Tuesday bill auctions.",
            "Elevated coupon payments enlarge quarterly interest bills immediately, swelling upcoming treasury borrowing volume and pushing auction yields steeper across maturities.",
            "Successive sovereign tenders attract weak dealer demand, prompting domestic lenders to pull back from voluntary bill purchases.",
        ],
        "generic_stall": "Sovereign debt management offices face uneven primary auction demand and rising quarterly refinancing costs.",
        "remedies": {
            "stabilize": "Expand sovereign issuance into ten-year fixed bonds, enact multi-year fiscal deficit caps, and hold contingency treasury cash during steep auction yield climbs.",
            "backfire": "Concentrate sovereign issuance into thirty-day floating bills, lift auction yield ceilings, and roll maturing treasury debt weekly during steep auction yield climbs.",
            "mismatch": "Consolidate scattered public agency bond tenders into a single biweekly treasury calendar so primary dealers settle awarded allotments cleanly during heavy issuance.",
        },
    },
    {
        "archetype": "A1_Autocatalytic_Runaway",
        "subsystem": "Options Dealer Short-Gamma Hedging Book",
        "sentences": [
            "Equity option market makers write put contracts for pension hedgers and neutralize minor daily stock index drift using liquid index futures.",
            "Overnight geopolitical headlines drive spot equity benchmarks directly through a dense belt of short-dated option strike prices.",
            "Dynamic hedging rules force dealers to short index futures into falling tape, pulling spot quotes through deeper strikes and enlarging mandatory hedge sales.",
            "Futures order books thin out completely inside twenty minutes as mechanical dealer hedging turns a moderate slip into an afternoon plunge.",
        ],
        "generic_stall": "Equity index derivatives desks report strained futures liquidity and heightened intraday execution costs around active strike clusters.",
        "remedies": {
            "stabilize": "Raise margin surcharges on concentrated near-expiry option strikes and schedule brief index auction pauses during steep declines to dampen mechanical futures hedging.",
            "backfire": "Trim exchange tick intervals on near-expiry option strikes and mandate continuous intraday delta hedging during steep declines to match rapid spot repricing.",
            "mismatch": "Space equity option maturity dates across staggered weekly calendars and filter duplicate quote revisions so exchange matching engines execute active trades smoothly.",
        },
    },

    # =========================================================================
    # A2_Congestion_Thrashing (8 cases; mismatch = A3)
    # =========================================================================
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Tri-Party Repo Collateral Allocation Engine",
        "sentences": [
            "A clearing bank pairs institutional money funds with dealer Treasury baskets through tri-party repo engines on calm morning sessions.",
            "Quarter-end balance-sheet reporting doubles concurrent dealer funding instructions half an hour prior to bank cutoff.",
            "Partial collateral mismatches compel allocation software to strip, substitute, and re-test bond baskets across thousands of accounts as unsettled tickets stack taller.",
            "Processing engines consume four-fifths of the morning clearing window cycling failed substitutions, leaving settled repo volume far below normal turnover.",
        ],
        "generic_stall": "Morning tri-party repo operations report slow trade finalization and mounting unfinished dealer allocations before cutoff.",
        "remedies": {
            "stabilize": "Group incoming dealer repo instructions into ten-minute clearing waves and freeze matched Treasury baskets until open morning transfers settle cleanly across accounts.",
            "backfire": "Feed incoming dealer repo instructions into fifteen-second retry loops and recycle partial Treasury baskets until open morning transfers clear across dealer accounts.",
            "mismatch": "Revise overnight repo collateral haircuts by small weekly increments using forward dealer funding surveys so margin pricing adapts smoothly across quarters.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Retail Mortgage Underwriting and Appraisal Queue",
        "sentences": [
            "Regional mortgage lenders guide home-refinance files from rate lock through licensed appraisal to funding inside thirty calendar days.",
            "Falling Treasury yields triple borrower loan submissions without expanding regional underwriting desks or residential appraiser rosters.",
            "Expiring rate locks inside crowded loan pipelines force officers to pull updated credit histories, fresh paystubs, and revised appraisals on files reviewed weeks ago.",
            "Underwriting staff spend entire days refreshing expired paperwork, pulling monthly funded mortgage closings well below pre-surge averages.",
        ],
        "generic_stall": "Retail mortgage operations experience mounting pipeline backlogs and declining weekly home-loan funding totals.",
        "remedies": {
            "stabilize": "Match active rate-locked intake to weekly underwriting staffing and give queued borrowers deferred lock dates so loan officers finish started residential mortgages.",
            "backfire": "Promote zero-fee promotional rate locks across regional branches and require weekly credit refreshes so queued borrowers hold stalled residential mortgages active.",
            "mismatch": "Revise retail mortgage rate sheets in gradual quarter-point steps using live Treasury futures so borrower application demand shifts smoothly across upcoming quarters.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Equity Limit-Order Book Matching Gateway",
        "sentences": [
            "An electronic stock exchange ingests resting institutional bids and executes block trades inside sub-millisecond matching windows.",
            "Surprise national payroll numbers unleash huge bursts of quote cancellations and penny price tweaks across high-speed broker ports.",
            "Matching threads churn through modified resting quotes as stale client orders miss moving top prices and send fresh replacement messages straight back.",
            "Exchange message counts climb to record highs even as actual executed stock share turnover withers during opening commerce.",
        ],
        "generic_stall": "Electronic equity venues experience degraded execution quality and slower trade confirmations during busy trading sessions.",
        "remedies": {
            "stabilize": "Enforce minimum resting durations on equity limit quotes and raise heavy message-to-fill surcharges across busy exchange matching ports.",
            "backfire": "Eliminate minimum resting durations on equity limit quotes and activate open-access cancel-replace ports across busy exchange matching gateways.",
            "mismatch": "Calibrate quarterly maker-taker equity rebates in small steps using forward order-book depth projections across busy exchange matching gateways.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Cross-Border Correspondent Wire Compliance Desk",
        "sentences": [
            "International clearing banks screen commercial trade wires against sanctions lists and release settled foreign supplier invoices within one day.",
            "Broadened export directives flag thousands of routine textile and machinery remittances carrying abbreviated beneficiary street names.",
            "Compliance teams bounce incomplete messages back to originating banks, where resubmitted transfers crowd into live queues alongside fresh daily invoices.",
            "Analysts devote entire weeks sorting bounced queries while daily cleared foreign supplier payments shrink to a fraction of routine flow.",
        ],
        "generic_stall": "Correspondent banking desks report delayed international invoice clearing and mounting unresolved payment inquiries.",
        "remedies": {
            "stabilize": "Check structured beneficiary address fields before wire admission and route returned queries into separate repair desks so main lanes settle trade wires.",
            "backfire": "Tighten keyword alert filters across every wire field and instruct sending branches to retransmit flagged supplier invoices daily so automated filters pass.",
            "mismatch": "Adjust quarterly correspondent wire rates in small increments using forward maritime export bookings so bank clearing tariffs track global commerce evenly.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Corporate Bankruptcy Court Restructuring Docket",
        "sentences": [
            "Commercial bankruptcy judges sign debtor financing orders and confirm corporate restructuring plans smoothly across moderate credit seasons.",
            "Tightening credit triples monthly corporate reorganization filings across retail chains and regional hotel operators at once.",
            "Jammed court calendars cause repeated postponements, letting interim cash orders lapse so attorneys file emergency extensions and updated valuations on stalled estates.",
            "Judges fill courtroom dockets hearing temporary extensions while confirmed corporate reorganization plans slide well below historical norms.",
        ],
        "generic_stall": "Commercial bankruptcy courts confront prolonged restructuring timelines and heavy pre-hearing motion volumes across active dockets.",
        "remedies": {
            "stabilize": "Open streamlined mediation tracks for smaller estates and grant full-case debtor financing timelines upfront so judges confirm corporate workout plans.",
            "backfire": "Trim interim debtor financing durations to fourteen days and mandate live courtroom testimony on every renewal motion so judges monitor stalled estates.",
            "mismatch": "Update statutory trustee fee tiers in measured yearly steps using leading corporate default indicators so bankruptcy courts build judicial staffing evenly.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Commodity Warehouse Receipt Title Registry",
        "sentences": [
            "An agricultural futures exchange turns physical elevator receipts into tradable electronic corn warrants across autumn harvests.",
            "Bumper Midwest corn yields double concurrent title-transfer filings ahead of December futures delivery notices.",
            "Mismatched moisture stamps trigger automated rejections, leading brokers to amend, cancel, and refile overlapping delivery bundles across crowded clerk desks.",
            "Registry clerks tie up whole weeks reconciling rejected paper transfers while verified physical grain deliveries trail far under futures demand.",
        ],
        "generic_stall": "Agricultural title registries encounter growing settlement delays and high administrative workloads during peak grain deliveries.",
        "remedies": {
            "stabilize": "Verify grain moisture certificates at country elevators before registry intake and pace daily submission slots so clerks settle clean warrants.",
            "backfire": "Open twenty-four-hour warrant refiling portals and allow grain brokers to upload split provisional receipts continuously so clerks process amended delivery bundles.",
            "mismatch": "Revise certified elevator storage fees in gradual seasonal increments using satellite crop-yield forecasts so warehouse inflows track autumn harvest supply evenly.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Health Insurance Claims Adjudication Clearinghouse",
        "sentences": [
            "Commercial medical payers adjudicate electronic clinic bills automatically and wire clean provider payments within two weeks.",
            "Updated procedure codes cause billing software across hundreds of medical offices to drop secondary modifier tags.",
            "Automated denials spark mass uploads of modified claim batches, swamping claims adjusters with overlapping appeals and conflicting copies of identical clinic visits.",
            "Examiners lose entire shifts reconciling repeat batches while weekly settled provider reimbursements lag far behind billed care.",
        ],
        "generic_stall": "Commercial health claims clearinghouses report growing reimbursement delays and strained billing operations across provider networks.",
        "remedies": {
            "stabilize": "Filter repeated batch uploads at intake portals, patch code-mapping tables centrally, and triage fresh invoices separately so adjusters pay clean bills.",
            "backfire": "Shorten automated denial turnaround windows to twenty-four hours, tighten coding edits, and direct clinic billing offices to upload revised claim batches continuously.",
            "mismatch": "Adjust commercial health plan premiums in modest quarterly increments using live clinic utilization records so actuarial tariffs track medical care volumes evenly.",
        },
    },
    {
        "archetype": "A2_Congestion_Thrashing",
        "subsystem": "Multi-Currency Continuous Linked Settlement Window",
        "sentences": [
            "A global foreign-exchange settlement utility pairs opposing currency legs inside a five-hour morning clearing window.",
            "A dual market holiday packs three days of corporate currency hedges into one compressed morning session.",
            "Partial funding gaps break paired currency trades into fragments, compelling settlement servers to split, shuffle, and recycle unsettled legs through queues.",
            "Internal queue churning eats up processing throughput and leaves settled cross-currency payment totals far under routine morning volume.",
        ],
        "generic_stall": "Foreign-exchange settlement utilities experience heavy session backlogs and uneven cross-currency payout completions.",
        "remedies": {
            "stabilize": "Pre-net bilateral currency flows prior to window opening and throttle split-ticket retries so clearing servers settle matched high-value foreign-exchange pairs.",
            "backfire": "Accelerate automated queue-recycling sweeps to thirty seconds and raise allowable sub-ticket splits so clearing servers push partial foreign-exchange legs forward.",
            "mismatch": "Update bilateral currency intraday margin levels in small monthly steps using forward option curves so holiday liquidity charges adjust evenly.",
        },
    },

    # =========================================================================
    # A3_Delayed_Oscillation (8 cases; mismatch = A4)
    # =========================================================================
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Commercial Hog Breeding Supply Cycle",
        "sentences": [
            "Livestock farms supply regional meatpacking plants reliably whenever wholesale pork quotes cover corn feed bills.",
            "An Asian export wave lifts slaughterhouse hog bids forty percent over five-year farm averages.",
            "Ranchers expand breeding sow herds heavily, though eighteen-month gestation delivers finished hogs once export buying fades; falling bids under feed cost force mass sow culling.",
            "Butcher counters run short of pork cuts one summer and overflowing barns sell hogs at steep losses two summers later.",
        ],
        "generic_stall": "Regional livestock markets experience destabilizing swings in wholesale meat availability and farm operating margins.",
        "remedies": {
            "stabilize": "Publish forward breeding-herd tallies and phase barn additions via multi-year packer contracts so regional hog output matches retail meat consumption.",
            "backfire": "Link subsidized agricultural barn credit to live slaughterhouse bids and fast-track full herd expansions via quarterly pork price premiums.",
            "mismatch": "Inspect finished carcass grades and farm herd-health records through third-party meat auditors so packer payouts reward verified quality over raw headcount.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Central Bank Lagging-Inflation Policy Desk",
        "sentences": [
            "A monetary policy committee steers overnight lending rates to balance domestic payrolls and household consumer prices.",
            "Energy shocks lift twelve-month backward consumer price indices well above the central bank's statutory band.",
            "Governors enact big consecutive rate hikes long ahead of tightening hitting home mortgages; hiring chills months past the inflation scare, prompting abrupt rate relief that overheats credit anew.",
            "Commercial borrowing conditions swing across consecutive cycles from harsh recessionary freezes to speculative credit booms.",
        ],
        "generic_stall": "Domestic credit conditions and commercial borrowing costs exhibit recurring instability across consecutive economic quarters.",
        "remedies": {
            "stabilize": "Move benchmark policy rates in measured quarter-point steps using forward factory order surveys while pausing across meetings so credit tightening lands evenly.",
            "backfire": "Move benchmark policy rates in abrupt full-point steps using twelve-month backward price gauges while acting at consecutive meetings so policy hits forcefully.",
            "mismatch": "Supplement headline consumer price averages using independent audits of regional apartment rents and household debt service so reviews catch hidden cost strains.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Dry-Bulk Ocean Freight Shipyard Ordering",
        "sentences": [
            "Commodity houses charter dry-bulk carriers routinely whenever Pacific iron-ore cargoes match active global tonnage.",
            "Rapid steel-mill restocking doubles spot vessel hire quotes along major ore and coal ocean lanes.",
            "Shipowners order record bulk fleets together, though three-year shipyard builds deliver hulls into cooling trade; daily hire sinks under fuel expense, halting yard orders until vessel scarcity returns.",
            "Maritime carriers collect windfall charter margins for two years and mothball surplus hulls across coastal bays afterward.",
        ],
        "generic_stall": "Dry-bulk maritime freight markets suffer severe multi-year instability in vessel utilization and daily charter rates.",
        "remedies": {
            "stabilize": "Guide fleet investment by global shipyard orderbook ratios and stagger hull commitments across multi-year charters so vessel tonnage matches commodity trade.",
            "backfire": "Boost ship-finance loan leverage by trailing Baltic freight indices and book immediate shipyard berths so carriers capture peak quarterly charter margins.",
            "mismatch": "Inspect actual voyage fuel burn and cargo-spoilage logs through marine surveyors so charter incentives reward vessel quality over total sailing days.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Metropolitan Commercial Office Development Pipeline",
        "sentences": [
            "Urban property builders add downtown workspace steadily as regional corporate employment grows across business districts.",
            "A software hiring boom pushes prime office vacancies under four percent and lifts commercial asking rents.",
            "Lenders finance competing glass towers concurrently, though four-year permitting and build schedules open vast unleased floors into a downturn; plunging rents freeze starts until space scarcity returns.",
            "Downtown leasing markets experience bidding wars for scarce suites one decade and half-vacant foreclosed towers four years on.",
        ],
        "generic_stall": "Metropolitan commercial real estate districts experience recurring booms and busts in vacancy rates and leasing income.",
        "remedies": {
            "stabilize": "Anchor construction credit to confirmed tenant pre-leases and track citywide permit pipelines so new office towers enter downtown supply gradually.",
            "backfire": "Raise speculative construction loan ratios on low downtown vacancy surveys and accelerate competing glass towers so builders capture peak urban rents.",
            "mismatch": "Inspect tenant solvency and verified suite occupancy through commercial appraisers so leasing incentives reward durable rent collections over gross signed footage.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Property-Catastrophe Reinsurance Renewal Market",
        "sentences": [
            "Global reinsurance syndicates price coastal hurricane treaties reliably across quiet seasons using actuarial wind models.",
            "Two urban storms inflict heavy property claims whose final loss totals emerge three quarters late.",
            "Syndicates double renewal quotes abruptly, drawing floods of outside capital into sidecars whose aggressive bidding cuts treaty prices beneath actuarial cost ahead of stormy years.",
            "Coastal treaty renewals jump to prohibitive peaks one January and plunge into steep underwriting deficits three years on.",
        ],
        "generic_stall": "Coastal reinsurance treaty renewals face erratic annual pricing shifts and unstable underwriting capital commitments.",
        "remedies": {
            "stabilize": "Price multi-year catastrophe treaties off long-horizon wind curves and moderate annual rate adjustments so underwriting capital holds steady across storm cycles.",
            "backfire": "Reset annual catastrophe treaties sharply off nine-month post-storm loss reports and deploy fresh sidecar capital aggressively so syndicates chase wide spreads.",
            "mismatch": "Inspect primary insurer roof-age portfolios and local building-code enforcement through field engineers so treaty rates reflect physical structural loss risk.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Semiconductor Wafer Foundry Capacity Planning",
        "sentences": [
            "Contract silicon foundries build lithography cleanrooms steadily alongside multi-year automotive and consumer electronics demand.",
            "Abrupt electronics orders build factory backlogs that appear inside quarterly distributor sheets months past retail peaks.",
            "Foundries commit billions to fresh fabs concurrently, opening wafer lines as consumer sales cool; collapsing chip quotes cancel equipment orders ahead of fresh silicon scarcity.",
            "Chipmakers ration microcontrollers to automakers during shortages and write down unutilized cleanroom halls two years on.",
        ],
        "generic_stall": "Semiconductor foundry utilization and wholesale chip pricing undergo recurring disruptive swings across product cycles.",
        "remedies": {
            "stabilize": "Link cleanroom builds to real-time end-device sell-through telemetry and commit equipment budgets in modular annual tranches so silicon supply tracks consumer demand.",
            "backfire": "Double quarterly foundry equipment budgets on wide distributor backlog sheets and cancel pending tool orders abruptly once warehouse chip inventory builds.",
            "mismatch": "Inspect finished wafer defect yields and long-term automotive field returns independently so fab incentives reward chip reliability over raw weekly wafer starts.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Seasonal Retail Apparel Procurement Desk",
        "sentences": [
            "A department-store buying desk matches seasonal coat deliveries against regional shopper traffic across branch stores.",
            "Delayed monthly store-inventory reconciliations mask an early-autumn winterwear rush for three whole weeks.",
            "Panic vendor reorders arrive past the cold snap, forcing deep clearance markdowns that push buyers to slash subsequent contracts and leave winter racks scarce again.",
            "Apparel floors pile high with discounted unsold coats one autumn and run short of core sizes the following winter.",
        ],
        "generic_stall": "Apparel retail divisions suffer recurring mismatches between store stock availability and seasonal customer traffic.",
        "remedies": {
            "stabilize": "Connect nightly store register scans to vendor schedules and hold seasonal order revisions inside narrow bands so coat inventory tracks shopper traffic.",
            "backfire": "Double rush vendor shipments on monthly store stockout logs and slash subsequent seasonal purchasing budgets in half following deep clearance markdowns.",
            "mismatch": "Audit net full-price store margins and garment return reasons independently so retail buyer pay rewards shopper satisfaction over gross unit shipments.",
        },
    },
    {
        "archetype": "A3_Delayed_Oscillation",
        "subsystem": "Municipal Pension Contribution Rate Board",
        "sentences": [
            "A city retirement committee calibrates annual employer payroll deposits to keep public pension assets aligned with retiree obligations.",
            "Five-year smoothed actuarial formulas delay showing heavy stock-market losses until municipal tax receipts already sag.",
            "Trustees levy steep pension surcharges during city downturns, yet grant contribution holidays off old bull-market highs just prior to fresh equity slumps.",
            "City budgets endure emergency tax hikes during recessions and premature funding pauses right ahead of steep portfolio drawdowns.",
        ],
        "generic_stall": "Municipal pension financing schedules create recurring fiscal strain across multi-year city operating budgets.",
        "remedies": {
            "stabilize": "Hold corridor contribution floors linked to current municipal payrolls and smooth market shifts across bounded yearly steps so city budgets remain predictable.",
            "backfire": "Recalculate sharp employer surcharges off five-year smoothed return tables and waive municipal pension deposits completely once lagged funding crosses par.",
            "mismatch": "Commission external actuarial reviews of actual retiree longevity and realized cash yields so pension oversight reflects true solvency over asset rallies.",
        },
    },

    # =========================================================================
    # A4_Proxy_Metric_Gaming (8 cases; mismatch = A5)
    # =========================================================================
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Consumer Auto-Loan Origination Branch Network",
        "sentences": [
            "Regional consumer finance branches underwrite used-vehicle loans by verifying borrower tax filings, credit histories, and vehicle book values.",
            "Senior leadership links monthly branch paychecks and promotions directly to gross newly funded loan volume.",
            "Loan officers approve weak applicants using verbal income claims and inflated dealer stickers while skipping employer verification callbacks.",
            "Quarterly origination numbers break company records; twelve-month vehicle repossessions and net credit charge-offs rise steeply across the loan book.",
        ],
        "generic_stall": "Consumer auto-lending portfolios report worsening credit performance and rising operational friction across retail branches.",
        "remedies": {
            "stabilize": "Tie retail branch pay to twelve-month borrower repayment performance checked by external loan reviewers using tax-transcript verification across funded vehicle contracts.",
            "backfire": "Tie retail branch pay to monthly new-loan approval numbers checked by regional sales reviewers using streamlined verbal income intake across funded vehicle contracts.",
            "mismatch": "Assign explicit monthly funding quotas and graduated capital fees per retail branch so fast-growing offices preserve common wholesale warehouse credit.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Structured Credit Rating Agency Mandate",
        "sentences": [
            "A credit rating agency examines pooled mortgage securities by testing borrower default correlations and regional housing recovery estimates.",
            "Underwriting banks shop structured deals across competing houses and pay advisory commissions upon winning top investment stamps.",
            "Commercial directors urge analysts to soften correlation inputs and accept thinner loss cushions while keeping structured bond mandates inside their house.",
            "Top-grade tranche volume hits historic peaks; underlying mortgage pools soon suffer heavy delinquencies and steep principal losses.",
        ],
        "generic_stall": "Structured mortgage-backed securities markets face deteriorating credit reliability and eroding investor confidence across rated tranches.",
        "remedies": {
            "stabilize": "Route bond rating mandates through an investor-funded clearinghouse and grade analyst teams on multi-year realized default accuracy across structured mortgage pools.",
            "backfire": "Route bond rating bonuses through quarterly deal-closing market share and grade analyst teams on rapid credit-committee turnaround across structured mortgage pools.",
            "mismatch": "Enforce yearly securitization volume caps per mortgage sponsor across institutional bond conduits so heavy originators preserve investor market depth.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Corporate Quarterly Earnings-Per-Share Program",
        "sentences": [
            "Industrial manufacturers allocate capital budgets across plant upkeep, engineering labs, and wholesale distribution channels.",
            "Compensation committees award equity grants whenever quarterly earnings per share top consensus estimates by one cent.",
            "Division chiefs defer turbine overhauls, freeze tooling upgrades, and push deeply discounted stock to wholesalers during the final week of each quarter.",
            "Published quarterly profits surpass Wall Street projections consecutively; factory breakdowns and warranty returns steadily erode multi-year cash flow.",
        ],
        "generic_stall": "Industrial manufacturing subsidiaries exhibit strained equipment reliability and weakening multi-year operating cash generation.",
        "remedies": {
            "stabilize": "Vest leadership equity off five-year cumulative free cash flow backed by third-party plant-upkeep inspections and distributor sell-through checks across industrial divisions.",
            "backfire": "Vest leadership equity off quarterly earnings-per-share streaks backed by strict division profit targets and quarter-end wholesale shipment pushes across industrial divisions.",
            "mismatch": "Divide corporate treasury capital into dedicated multi-year plant accounts with explicit usage fees so individual divisions preserve central balance sheets.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Retail Bank Cross-Selling Account Quota",
        "sentences": [
            "Community bank branches open household checking, savings, and credit-card accounts aligned with real borrowing and deposit needs across local neighborhoods.",
            "District directors enforce daily branch sales targets demanding eight distinct retail banking products per customer household.",
            "Facing dismissal threats, tellers enroll existing depositors into unrequested checking accounts and unauthorized credit cards using invented email addresses.",
            "Monthly account-growth charts rise steadily; customer disputes, federal enforcement fines, and retail deposit closures mount nationwide.",
        ],
        "generic_stall": "Retail banking branches confront rising regulatory compliance expenses and elevated household account attrition.",
        "remedies": {
            "stabilize": "Reward branch tellers for verified active household retention and mystery-shopper consent reviews while retiring daily new-account opening targets across retail branches.",
            "backfire": "Reward branch tellers for higher newly opened products per household and weekly branch sales rankings while enforcing daily sign-up targets across retail branches.",
            "mismatch": "Allocate distinct regional marketing budgets and teller staffing ceilings across busy branches so high-volume territories preserve central compliance review bandwidth.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Marketplace Gross Merchandise Volume Mandate",
        "sentences": [
            "An online wholesale marketplace links regional suppliers with retail shopkeepers and collects modest commissions on shipped goods.",
            "Venture partners anchor the next financing valuation to tripling quarterly gross merchandise turnover.",
            "Growth teams hand out generous buyer rebates letting merchants buy and resell identical cartons back and forth across affiliate storefronts.",
            "Reported gross sales volume triples inside two quarters; net contribution margins sink deeply negative while genuine merchant demand stalls.",
        ],
        "generic_stall": "Wholesale online marketplaces experience deteriorating unit profitability and growing working-capital burn across regional operations.",
        "remedies": {
            "stabilize": "Anchor financing milestones to audited net contribution margin and distinct physical deliveries while barring subsidized wash orders across wholesale storefronts.",
            "backfire": "Anchor financing milestones to tripling quarterly gross sales turnover and promotional buyer rebates while rewarding high-ticket order totals across wholesale storefronts.",
            "mismatch": "Enforce weekly per-merchant listing allocations and graduated warehouse staging charges across fulfillment hubs so heavy resellers preserve regional depot room.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Debt Collection Center Handle-Time Standard",
        "sentences": [
            "Consumer credit servicers staff regional telephone centers to negotiate realistic monthly repayment plans with delinquent credit-card borrowers.",
            "Operations directors evaluate collection staff around holding average telephone call duration under three minutes per borrower inquiry.",
            "Agents cut short complex financial-hardship discussions and log flimsy verbal promises to pay while keeping calls inside clock targets.",
            "Weekly handle-time metrics surpass company goals; actual ninety-day cash recoveries fall far beneath historical collection baselines.",
        ],
        "generic_stall": "Consumer debt servicing centers report declining net cash recoveries and rising late-stage account charge-offs.",
        "remedies": {
            "stabilize": "Pay collection staff for ninety-day cured loan balances and recorded-call quality reviews while dropping maximum telephone duration caps across desks.",
            "backfire": "Pay collection staff for higher daily dialed call numbers and strict two-minute duration caps while accelerating outbound dialer speeds across desks.",
            "mismatch": "Assign dedicated outbound dialer bandwidth allocations to separate servicing queues so high-volume reminder campaigns preserve specialized borrower hardship desks.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Commercial Property Claims Closure Scorecard",
        "sentences": [
            "A commercial insurer staffs regional field adjusters to examine industrial warehouse fire and windstorm property losses thoroughly.",
            "Claims directors link regional office stipends to closing submitted policyholder claim files inside ten business days.",
            "Adjusters issue rushed partial denials on complex business-interruption filings and lowball structural estimates while clearing cases off open dockets fast.",
            "Ten-day file-closure scores exceed ninety percent; bad-faith lawsuit verdicts and corporate policyholder cancellations mount sharply across territories.",
        ],
        "generic_stall": "Commercial property insurers confront surging claims litigation expenses and deteriorating corporate policyholder retention.",
        "remedies": {
            "stabilize": "Score regional adjusters on external post-settlement accuracy reviews and low dispute reversal rates across commercial property insurance filings.",
            "backfire": "Score regional adjusters on firm seven-day file-closure deadlines and higher weekly closed-case totals across commercial property insurance filings.",
            "mismatch": "Assign fixed daily appraisal-engineer hours per regional branch with graduated surge fees so urban storms preserve claims desk bandwidth.",
        },
    },
    {
        "archetype": "A4_Proxy_Metric_Gaming",
        "subsystem": "Institutional Annual Volatility-Adjusted Mandate",
        "sentences": [
            "Pension consultants hire alternative asset funds showing resilient risk-adjusted returns across multi-year equity and bond market cycles.",
            "Allocation committees retain or fire external funds based on trailing twelve-month returns divided by monthly return swings.",
            "Portfolio desks write deep out-of-the-money index crash puts, collecting silky monthly option premiums while building concentrated tail exposure.",
            "Twelve-month smoothness ratios top peer rankings until a brief equity drop wipes out five years of accumulated gains.",
        ],
        "generic_stall": "Alternative institutional investment mandates suffer abrupt capital drawdowns after extended periods of smooth reported performance.",
        "remedies": {
            "stabilize": "Inspect underlying options Greeks through prime-broker risk reviews and evaluate fund teams across multi-year crash stress tests inside mandates.",
            "backfire": "Enforce tighter twelve-month monthly-return smoothness screens and replace fund teams promptly once quarterly return dispersion exceeds peers inside mandates.",
            "mismatch": "Set distinct margin limits per external fund inside pension collateral accounts so aggressive option desks preserve common financing headroom.",
        },
    },

    # =========================================================================
    # A5_Commons_Depletion (8 cases; mismatch = A6)
    # =========================================================================
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Syndicated Uncommitted Corporate Credit Line",
        "sentences": [
            "Forty mid-market industrial manufacturers draw short-term working capital from an uncommitted revolving credit facility syndicated by regional lenders.",
            "Macroeconomic jitters convince corporate finance treasurers that bank balance-sheet liquidity may tighten prior to quarter-end reporting dates.",
            "Finance chiefs draw precautionary cash into money-market accounts ahead of peer borrowers, rapidly exhausting aggregate syndicate lending headroom.",
            "Available credit runs dry inside four days, cutting off routine payroll loans to solvent factories holding active orders.",
        ],
        "generic_stall": "Corporate working-capital syndicates confront sudden liquidity tightness and uneven access to short-term manufacturing credit.",
        "remedies": {
            "stabilize": "Establish firm per-borrower credit quotas with sliding drawdown charges across the bank syndicate so solvent factories hold assured working capital.",
            "backfire": "Enlarge uncommitted bank syndicate credit capacity with uniform borrower eligibility across the lending pool so corporate treasurers draw working capital freely.",
            "mismatch": "Track bank syndicate equity cushions weekly and resolve persistent funding deficits while calm loan spreads hide shrinking balance-sheet headroom across lenders.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Regional Merchant Card-Fraud Liability Pool",
        "sentences": [
            "Sixty online retailers insure card-not-present chargeback losses inside a joint merchant indemnity fund backed by uniform sales dues.",
            "Holiday checkout competition tempts shop owners to disable address and security-code verification for faster web conversion.",
            "Joint indemnity reserves cover individual store fraud at uniform rates, letting lax web checkouts drive yearly chargeback payouts sharply upward.",
            "Emergency indemnity assessments spike across retailers, draining reserves and shutting careful shops out of affordable card acceptance.",
        ],
        "generic_stall": "Online merchant payment networks suffer escalating card-fraud assessments and rising retail processor terminations.",
        "remedies": {
            "stabilize": "Price merchant indemnity dues via store-specific chargeback ratios and steep per-retailer deductibles across the joint online payment fund.",
            "backfire": "Lift uniform pool dues slightly and enlarge joint indemnity credit lines via equal member terms across the online payment fund.",
            "mismatch": "Audit unrealized chargeback loss reserves quarterly and adjust merchant risk pricing while calm checkout fees obscure shrinking fund solvency across shops.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Inter-County Corporate Tax-Abatement Bidding",
        "sentences": [
            "Six suburban counties finance regional highway bridges, municipal water mains, and technical colleges from one metropolitan commercial tax base.",
            "Logistics corporations solicit competing relocation bids for a regional headquarters inside that single metropolitan labor basin.",
            "County boards grant steeper twenty-year property-tax waivers to poach corporate offices from adjoining districts, eroding regional tax receipts.",
            "Bridge upkeep and technical college budgets deteriorate across the entire metro region despite unchanged total employment.",
        ],
        "generic_stall": "Neighboring municipal districts experience eroding public-service budgets and mounting infrastructure maintenance backlogs.",
        "remedies": {
            "stabilize": "Enact a metropolitan tax-base compact imposing firm per-project abatement ceilings across six suburban counties preserving regional bridge and college budgets.",
            "backfire": "Add state relocation matching grants funding uncapped local property-tax waivers across six suburban counties attracting regional corporate office headquarters.",
            "mismatch": "Audit multi-year bridge-depreciation reserves directly and align property assessments while steady bond ratings hide widening structural upkeep deficits across districts.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Mutual Marine Protection Insurance Club",
        "sentences": [
            "Independent cargo shipowners fund collision and oil-spill claims inside a mutual protection club backed by uniform tonnage dues.",
            "Narrow freight margins tempt vessel owners to postpone dry-dock repairs and hire junior bridge crews.",
            "Mutual club funds absorb individual casualty losses at equal rates, letting corner-cutting fleets push yearly marine payouts sharply upward.",
            "Emergency supplementary dues spike across members, driving disciplined shipowners away from the mutual association.",
        ],
        "generic_stall": "Mutual maritime liability clubs face rising annual casualty assessments and growing membership departures among shipowners.",
        "remedies": {
            "stabilize": "Set annual mutual dues via vessel safety inspections and high operator deductibles across the club so careless fleets fund casualties.",
            "backfire": "Raise uniform tonnage dues slightly and enlarge mutual catastrophe credit lines via equal terms across the club to absorb casualties.",
            "mismatch": "Monitor unrealized claim-reserve ratios quarterly and fix persistent premium shortfalls while smooth renewal notices hide shrinking club equity across fleets.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Institutional Equity Block Dark Pool",
        "sentences": [
            "Pension funds and mutual desks cross large stock blocks privately inside a crossing venue built for modest market impact.",
            "Venue directors admit unvetted high-speed trading desks alongside long-only funds at zero message ceilings.",
            "Fast proprietary algorithms ping resting pension blocks with tiny probe orders, harvesting adverse price drift ahead of slow institutional fills.",
            "Pension desks cancel resting block orders, leaving crossing execution thin and costly across the venue.",
        ],
        "generic_stall": "Private institutional equity crossing venues report shrinking block fill sizes and rising execution slippage.",
        "remedies": {
            "stabilize": "Enforce large minimum block sizes, assign per-firm fill-quality tiers, and price rapid probe traffic across the institutional crossing venue.",
            "backfire": "Drop broker access dues, widen permitted micro-order types, and lift message ceilings across the institutional equity crossing venue.",
            "mismatch": "Monitor net pension block-fill ratios weekly and address declining institutional participation while brisk share turnover hides silent venue erosion.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "State-Backed Municipal Bond Guarantee Fund",
        "sentences": [
            "Rural townships across one state issue modest-yield public debt backed by a state-level municipal credit guarantee account.",
            "Cheap guaranteed borrowing encourages local town councils to finance speculative convention centers and municipal resort arenas.",
            "Local jurisdictions capture construction payrolls while shifting default exposure onto state guarantee funds, dragging collective coverage ratios downward.",
            "Credit downgrades hit the guarantee account, lifting road and utility borrowing spreads across fiscally disciplined towns.",
        ],
        "generic_stall": "Statewide municipal bond pools face rating pressure and rising borrowing spreads across participating local governments.",
        "remedies": {
            "stabilize": "Set strict debt-to-revenue quotas per township and levy risk-tiered guarantee premiums across the state municipal bond guarantee account.",
            "backfire": "Raise aggregate borrowing authorization modestly and preserve uniform guarantee premiums across the state municipal bond credit guarantee account.",
            "mismatch": "Inspect township debt-service cash balances quarterly and trim local operating shortfalls while uniform triple-A yields mask gradual credit wear.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Exchange Certified Copper Delivery Warehouses",
        "sentences": [
            "Cable factories and metal merchants take physical copper delivery from certified port sheds leased under uniform monthly storage rent.",
            "Wide futures carry spreads make parking cathode metal inside certified sheds more lucrative than shipping copper to wire mills.",
            "Major trading houses book vast shed floors at uniform tariffs, jamming loading doors and stretching physical load-out queues across months.",
            "Industrial wire makers confront acute raw-copper delivery delays and steep local surcharges despite packed port warehouses.",
        ],
        "generic_stall": "Physical base-metal delivery hubs experience protracted warehouse load-out queues and widening regional manufacturer premiums.",
        "remedies": {
            "stabilize": "Enforce per-merchant tonnage limits and escalate monthly shed rent on parked copper lots across certified exchange delivery warehouses.",
            "backfire": "Certify two new port storage sheds under uniform monthly rent schedules and open entry rules across certified exchange delivery warehouses.",
            "mismatch": "Track ready-to-load dock crane output daily and repair structural equipment wear while high stored-tonnage reports look comfortably abundant.",
        },
    },
    {
        "archetype": "A5_Commons_Depletion",
        "subsystem": "Central Bank Collateralized Overnight Repo Window",
        "sentences": [
            "Domestic commercial lenders tap a central bank overnight liquidity window accepting corporate loans as pledged emergency collateral.",
            "Tightening interbank markets prompt aggressive banks to pledge weaker business paper at opening bell to finance asset growth.",
            "Early pledges eat up aggregate facility collateral headroom rapidly, shutting conservative lenders out during late settlement squeezes.",
            "Overnight borrowing spreads jump across solvent regional banks once aggregate window headroom runs dry.",
        ],
        "generic_stall": "Domestic overnight interbank funding windows suffer tight end-of-day liquidity and erratic short-term borrowing rates.",
        "remedies": {
            "stabilize": "Assign institution-specific daily borrowing quotas and tiered collateral usage fees across the central bank overnight liquidity repo window.",
            "backfire": "Broaden accepted commercial loan tiers modestly and preserve unpartitioned first-come borrowing access across the central bank overnight repo window.",
            "mismatch": "Publish daily bank liquidity-coverage balances openly and resolve structural deposit shortfalls while calm overnight rates hide tightening solvency cushions.",
        },
    },

    # =========================================================================
    # A6_Buffer_Cliff_Collapse (8 cases; mismatch = A7)
    # =========================================================================
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Fixed Exchange-Rate Central Bank Vault",
        "sentences": [
            "Monetary authorities defend a fixed currency peg against the dollar to stabilize import invoices for domestic factories.",
            "Chronic trade deficits create persistent net dollar demand exceeding export receipts across commercial banks.",
            "Currency desks sell sovereign vault dollars session after session; retail booths quote an unmoving exchange rate while uncommitted holdings thin down.",
            "Vault reserves touch zero on Tuesday afternoon, snapping the currency peg in a forty-percent devaluation.",
        ],
        "generic_stall": "Foreign-exchange markets face sudden currency instability and disrupted import settlement across domestic commercial banks.",
        "remedies": {
            "stabilize": "Publish weekly uncommitted foreign-exchange holdings openly, trim fiscal deficits early, and widen currency bands while sovereign vault dollars remain ample.",
            "backfire": "Publish daily retail exchange quotes openly, arrange off-balance-sheet forward swaps early, and hold narrow currency bands while spot quotes remain calm.",
            "mismatch": "Enforce chronological payment ordering on commercial import wires and release netted export receipts upfront so blocked dollar transfers clear port.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Defined-Benefit Corporate Pension Trust",
        "sentences": [
            "Mature industrial manufacturers pay employee retirement checks out of historically overfunded corporate pension trusts.",
            "Growing retiree rosters lift benefit disbursements persistently past trust bond coupons and equity dividends.",
            "Executives pause corporate cash deposits and draw down accumulated prior equity; earnings reports show calm numbers across six smooth spans as trust assets erode.",
            "Statutory funding minimums trip once accumulated equity vanishes, forcing an immediate billion-dollar cash injection and credit downgrade.",
        ],
        "generic_stall": "Corporate treasury teams confront unexpected statutory pension funding demands and sudden balance-sheet strain.",
        "remedies": {
            "stabilize": "Track net pension cash outflow quarterly and resume steady employer cash deposits while corporate trust assets remain above statutory floors.",
            "backfire": "Hold zero employer cash deposits quarterly and lift assumed equity return projections while corporate earnings reports remain above analyst estimates.",
            "mismatch": "Establish ordered payment schedules across pension trustees, senior lenders, and union benefit funds so tangled restructuring agreements close promptly.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Fixed-Tariff Retail Energy Supplier Hedge",
        "sentences": [
            "Regional electric retailers supply residential household power under twelve-month locked utility bills backed by pre-bought natural-gas forward contracts.",
            "Tight global liquefied-gas markets lift wholesale generation tariffs across three consecutive billing quarters.",
            "Pre-bought forward strips hold monthly household bills flat; unhedged replacement procurement erodes corporate net worth month by month behind routine customer invoices.",
            "Remaining forward strips expire together in November, plunging the power retailer into abrupt receivership.",
        ],
        "generic_stall": "Regional retail power suppliers face acute operating margin distress and disrupted customer billing continuity.",
        "remedies": {
            "stabilize": "Audit rolling forward-hedge coverage monthly and raise residential power bills incrementally alongside wholesale gas curves before legacy contracts expire.",
            "backfire": "Hold locked residential power bills monthly and silence internal hedge-expiry notices alongside predictable customer billing receipts before winter arrives.",
            "mismatch": "Enforce ordered bilateral netting across power generators, grid operators, and retail suppliers so locked collateral escrows clear on schedule.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Sovereign Fuel-Subsidy Stabilization Account",
        "sentences": [
            "Energy-importing finance ministries maintain controlled diesel pump tariffs using oil revenues parked inside an offshore stabilization account.",
            "Climbing international crude benchmarks widen monthly treasury subsidies separating landed refinery invoices from controlled domestic pump rates.",
            "Weekly transfers drain offshore principal continuously; commuter bus fares remain unchanged across urban routes while sovereign fund balances dwindle.",
            "Mid-quarter account exhaustion triggers a hundred-percent pump hike and halts national freight haulage.",
        ],
        "generic_stall": "Domestic fuel distribution networks confront abrupt wholesale price shocks and disrupted commercial freight supply.",
        "remedies": {
            "stabilize": "Disclose monthly stabilization-account balances openly and tie gradual pump-price indexing to landed crude costs closing structural subsidy drains.",
            "backfire": "Retain controlled retail diesel prices by ministry decree and mute internal fund-depletion notices keeping commuter bus fares flat.",
            "mismatch": "Sequence refinery customs releases and bank trade credits under clear priority rules so mutually paused fuel-cargo settlements clear port.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Coastal Property Insurer Retained Capital",
        "sentences": [
            "Coastal homeowner carriers write residential windstorm policies supported by decades of retained underwriting surplus capital.",
            "Rising lumber and roof-contractor repair bills push routine claim checks persistently past yearly homeowner premium receipts.",
            "Retained surplus covers back-to-back underwriting deficits; policyholders receive unchanged renewal bills and crisp service grades while statutory solvency thins.",
            "Capital falls beneath state floors one quarter, prompting regulators to freeze underwriting and cancel policies across coastal counties.",
        ],
        "generic_stall": "Regional homeowner insurance carriers encounter sudden regulatory solvency intervention and disrupted residential policy coverage.",
        "remedies": {
            "stabilize": "Measure core underwriting margins separately from legacy surplus and raise coastal renewal rates early when contractor repair inflation climbs.",
            "backfire": "Retain flat coastal renewal rates to defend retention scores and defer internal surplus reviews when policyholder satisfaction scores hold.",
            "mismatch": "Mandate ordered claim-payout timelines across insurers, mortgage servicers, and roof contractors so mutually stalled repair checks clear promptly.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Grain Exporter Carryover Silo Stock",
        "sentences": [
            "Agricultural export cooperatives fulfill monthly wheat contracts out of concrete interior silos along rail spurs.",
            "Two poor harvests leave newly cut local grain well short of contracted export tonnage.",
            "Managers cover outbound trains from multi-year carryover stock; port loadings and spot grain quotes continue routinely while deep silo bins thin out.",
            "Carryover bins scrape bare mid-season, forcing immediate contract defaults across twelve docked ocean bulkers.",
        ],
        "generic_stall": "Grain export cooperatives face sudden contract fulfillment failures and disrupted coastal vessel loading schedules.",
        "remedies": {
            "stabilize": "Weigh physical carryover silo tonnage directly post-harvest and trim forward export contracts early when regional crop yields fall short.",
            "backfire": "Honor contracted monthly export schedules across docked ships and suspend silo-depth checks early when spot port loadings run routinely.",
            "mismatch": "Sequence rail-elevator title transfers and port customs clearances under priority rules so mutually paused grain vessels finish loading promptly.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Microfinance Loan-Loss Provision Account",
        "sentences": [
            "Community microfinance lenders serve neighborhood market vendors backed by unallocated loan-loss provisions accumulated over prosperous years.",
            "Local factory closures push missed weekly vendor loan installments persistently upward across outer urban market districts.",
            "Accountants draw down unallocated provisions each quarter to smooth reported income; uncollectible arrears pile up behind tidy earnings statements.",
            "Audited losses plunge straight into negative net worth once provisions vanish, shuttering neighborhood branches abruptly.",
        ],
        "generic_stall": "Community microfinance institutions experience abrupt capital write-downs and interrupted local vendor lending operations.",
        "remedies": {
            "stabilize": "Publish raw thirty-day borrower delinquency ratios monthly and tighten local loan underwriting early when vendor repayments slip under projections.",
            "backfire": "Release remaining unallocated loss provisions quarterly and silence branch delinquency alerts early when headline net earnings statements remain positive.",
            "mismatch": "Establish ordered repayment priorities across neighborhood lending groups so mutually delayed co-signed vendor installments clear on regular collection schedules.",
        },
    },
    {
        "archetype": "A6_Buffer_Cliff_Collapse",
        "subsystem": "Aluminum Smelter Fixed Power-Credit Contract",
        "sentences": [
            "Primary aluminum smelters run continuous reduction potlines profitably under ten-year contracted wholesale electricity credits.",
            "Regional grid transitions double market industrial power tariffs across the last five years of those contracted credits.",
            "Legacy discounts obscure mounting true energy bills; ingot shipments and operating statements report healthy figures while unit competitiveness erodes.",
            "Market power tariffs hit the morning contracted credits expire, turning smelting margins deeply negative and shutting potlines permanently.",
        ],
        "generic_stall": "Primary metal smelters encounter abrupt operating-cost distress and sudden industrial production halts.",
        "remedies": {
            "stabilize": "Benchmark plant economics against live market power curves yearly and fund furnace retrofits before legacy electricity credits expire.",
            "backfire": "Operate aging potlines at maximum output under legacy electricity credits yearly and postpone furnace retrofits toward contract renewal.",
            "mismatch": "Enforce ordered raw-alumina deliveries and utility-billing settlement priorities across plant accounts so mutually paused industrial supply contracts clear.",
        },
    },

    # =========================================================================
    # A7_Circular_Deadlock (8 cases; mismatch = A8)
    # =========================================================================
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Real-Time Gross Settlement Interbank Rail",
        "sentences": [
            "Clearing banks move trillions in corporate customer wires across a central real-time gross payment rail.",
            "Morning credit jitters prompt treasury desks at rival lenders to guard intraday reserve cash defensively.",
            "Northbank holds wires to Metrobank waiting on Tradebank, Metrobank withholds transfers to Tradebank waiting on Northbank, and Tradebank pauses payouts waiting on Metrobank.",
            "Settled payment volume dries up ahead of afternoon cutoff despite abundant combined reserve cash across the rail.",
        ],
        "generic_stall": "Interbank real-time payment rails experience severe intraday settlement stalls despite adequate banking-system cash.",
        "remedies": {
            "stabilize": "Run multilateral offsetting cycles every ten minutes and enforce morning payment release schedules with central bank priority preemption across stalled queues.",
            "backfire": "Set afternoon settlement cutoff clocks three hours later and open standby waiting sub-accounts with deferred payment release options across stalled queues.",
            "mismatch": "Quarantine impaired clearing members behind hard bilateral exposure caps and phase distressed wind-downs so sudden bank failures spare healthy settlement peers.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Treasury Securities Lending Delivery Chain",
        "sentences": [
            "Primary dealers and global custodians clear Treasury repo and short-cover deliveries inside an electronic bond depository.",
            "A tight bond auction leaves one benchmark ten-year note scarce across interconnected lending desks.",
            "Custodian Alpha refuses note delivery to Dealer Beta unless Fund Gamma returns notes, while Fund Gamma cannot ship identical bonds locked by Custodian Alpha.",
            "Electronic clearing queues block every bond leg at once, piling up fail-to-deliver fines as securities stop moving.",
        ],
        "generic_stall": "Electronic sovereign bond clearinghouses experience elevated fail-to-deliver rates and stalled multi-party securities settlements.",
        "remedies": {
            "stabilize": "Activate joint chain-netting sweeps and mandate prioritized partial deliveries with timed buy-in preemption across blocked Treasury custodian accounts.",
            "backfire": "Grant five-day electronic bond delivery grace windows together with secondary deferred instruction buckets across blocked Treasury custodian accounts.",
            "mismatch": "Enforce strict position transfer ceilings on insolvent primary dealers and auction distressed bond books in bounded slices protecting solvent custodians.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Commercial Construction Lien-Waiver Escrow",
        "sentences": [
            "Commercial real estate projects disburse monthly draw payments from construction lenders through general contractors to trade crews.",
            "Disputes over steel overruns leave project stakeholders refusing to sign documents ahead of neighboring counterparties.",
            "The bank refuses disbursement unless trades sign lien waivers, trade crews withhold waivers absent payment checks, and the contractor blocks checks absent bank cash.",
            "Tower cranes stand idle over the jobsite for weeks while legal bills climb and draw escrows refuse to clear.",
        ],
        "generic_stall": "Commercial construction projects face prolonged disbursement freezes and halted contractor work across active sites.",
        "remedies": {
            "stabilize": "Execute conditional statutory waivers together via a neutral escrow sequence with prioritized trade payouts across blocked commercial construction draws.",
            "backfire": "Grant forty-five-day grace periods via separate legal review panels with backup escrow reserve stages across blocked commercial construction draws.",
            "mismatch": "Ring-fence insolvent trade subcontractors behind hard bonding limits and phased replacement tenders so unfinished scope spares healthy trade crews.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Cross-Border Letter-of-Credit Trade Loop",
        "sentences": [
            "Maritime exporters, ocean carriers, and import banks settle container invoices via documented letters of credit.",
            "Tighter currency controls leave export participants refusing to hand over paperwork before binding cash or title.",
            "The import bank pauses wire payment absent clean lading bills, the carrier retains lading absent ocean charges, and the exporter needs bank cash for freight.",
            "Loaded factory turbines sit unpaid along the quay accruing demurrage as documentary steps refuse to budge.",
        ],
        "generic_stall": "Cross-border trade-finance desks encounter stalled shipment clearances and mounting port demurrage charges.",
        "remedies": {
            "stabilize": "Deploy electronic escrow lading bills using atomic title-versus-payment release and prioritized bank bridge lines across stalled documentary trades.",
            "backfire": "Issue thirty-day letter-of-credit presentation extensions using additional correspondent confirmation tiers and backup clearing banks across stalled documentary trades.",
            "mismatch": "Enforce hard regional exposure limits on weak trade-finance banks and trim distressed credit lines orderly so defaults spare healthy export corridors.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Sovereign Debt Restructuring Inter-Creditor Table",
        "sentences": [
            "Defaulted sovereign nations negotiate debt workouts across official bilateral creditors, private bondholders, and multilateral monetary funds.",
            "Distrust over loss sharing makes rival creditor blocs tie formal approval to competing groups signing first.",
            "Bilateral governments condition debt relief on bondholder haircuts, bondholders condition concessions on published bilateral terms, and multilateral loans require approval from each bloc.",
            "Workouts drag across eighteen idle months as sovereign debt stays unscheduled and domestic trade contracts.",
        ],
        "generic_stall": "Sovereign debt workouts experience protracted negotiations and stalled multilateral financial stabilization disbursements.",
        "remedies": {
            "stabilize": "Establish a fixed joint mediation calendar with comparability rules and interim priority lender tranches across stalled sovereign creditor blocs.",
            "backfire": "Authorize open-ended sovereign standstill periods with separate bilateral consultation panels and deferred signing milestones across stalled sovereign creditor blocs.",
            "mismatch": "Isolate defaulted sovereign debt inside ring-fenced national bank units behind firm loss ceilings so restructuring hits spare peer regional lenders.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Multi-Party Residential Property Closing Chain",
        "sentences": [
            "Title agencies coordinate sequential home closings where families apply equity proceeds from selling prior houses.",
            "Tighter mortgage underwriting eliminates bridge loans across sequential households closing inside one metro market.",
            "Family A cannot purchase House B before selling House A to Family C, whose relocation trust withholds proceeds unless Family A vacates first.",
            "Approved title escrows stay parked past rate-lock deadlines with deeds unrecorded across every home.",
        ],
        "generic_stall": "Residential title and escrow offices confront stalled property closings and expiring borrower mortgage commitments.",
        "remedies": {
            "stabilize": "Run synchronized same-hour clearinghouse deed recording backed by prioritized escrow bridge lines across stalled metropolitan residential property closings.",
            "backfire": "Issue sixty-day purchase-contract closing contingencies backed by secondary deferred escrow trust accounts across stalled metropolitan residential property closings.",
            "mismatch": "Cap per-lender credit exposure to strained regional homebuilders behind firm underwriting rules so one builder's collapse spares adjacent housing tracts.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Inter-Dealer Derivatives Novation Clearing Queue",
        "sentences": [
            "Swap dealers transfer active interest-rate contracts across clearing counterparties during weekly portfolio compression cycles.",
            "Intraday margin tightening leaves swap desks refusing incoming assignments absent prior collateral release.",
            "Desk X blocks a swap transfer from Desk Z requiring margin release from Desk Y, while Desk Y withholds collateral requiring confirmation from Desk Z.",
            "Portfolio compression ceases across connected swap desks, trapping regulatory capital and halting notional reductions.",
        ],
        "generic_stall": "Interest-rate derivatives clearing desks report stalled portfolio compression runs and elevated locked margin balances.",
        "remedies": {
            "stabilize": "Execute simultaneous atomic compression batches netting offsetting swaps together with mandated margin release ordering across stalled interest-rate dealer books.",
            "backfire": "Set forty-eight-hour novation confirmation windows together with secondary reserve collateral buckets across stalled interest-rate swap dealer clearing books.",
            "mismatch": "Cap forced swap-book transfers from insolvent dealers and auction excess risk in segmented rounds so solvent clearing members stay safe.",
        },
    },
    {
        "archetype": "A7_Circular_Deadlock",
        "subsystem": "Trade-Credit Invoice Factoring Settlement Ring",
        "sentences": [
            "Regional grocers, wholesalers, and trucking outfits settle supply invoices across commercial trade credit.",
            "A warehouse billing outage leaves interdependent local firms withholding cash absent upstream receipts from counterparties.",
            "The grocer blocks wholesaler payouts needing warehouse sign-off, the carrier withholds sign-off needing freight payment, and the wholesaler needs grocer cash to pay haulers.",
            "Disbursements halt across the local trade ring, stalling fresh produce deliveries despite solvent firm balance sheets.",
        ],
        "generic_stall": "Regional supply-chain trade-credit networks experience frozen invoice disbursements and stalled vendor payments.",
        "remedies": {
            "stabilize": "Run joint invoice-netting clearing with ordered partial-release settlement rules via a regional factor across blocked wholesale supply-chain receivables.",
            "backfire": "Authorize net-ninety commercial payment terms with extra dispute-review staging queues via regional clerks across blocked wholesale supply-chain receivables.",
            "mismatch": "Isolate bankrupt wholesale distributors behind tight credit-insurance caps and phased store handoffs so bad debts spare healthy regional suppliers.",
        },
    },

    # =========================================================================
    # A8_Cascading_Spillover (8 cases; mismatch = A1)
    # =========================================================================
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Derivatives Clearinghouse Member Default Allocation",
        "sentences": [
            "Central clearinghouses interpose between futures traders while holding member default funds for isolated broker insolvencies.",
            "Wild natural-gas jumps bankrupt a mid-sized commodity clearing broker carrying concentrated energy books.",
            "Clearing charters port the bankrupt broker's entire open portfolio to surviving clearing members squeezed at equity floors, tipping the next-weakest member into default.",
            "Involuntary book transfers topple active clearing desks one after another as futures settlement halts exchange-wide.",
        ],
        "generic_stall": "Central derivatives clearinghouses face acute member capital strain and disrupted futures contract porting across desks.",
        "remedies": {
            "stabilize": "Cap defaulted broker position transfers at surviving capital headroom, tear up unmatchable contracts orderly, and auction bounded slices across clearing desks.",
            "backfire": "Port defaulted broker position transfers across surviving member books, absorb excess open contracts proportionally, and run continuous trading across clearing desks.",
            "mismatch": "Install graduated intraday energy price collars and lengthen margin-curing windows so sharp gas swings dampen rapid forced position liquidations.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Regional Bank Uninsured Deposit Migration",
        "sentences": [
            "Mid-sized regional lenders hold comparable commercial real estate portfolios funded by local business checking accounts.",
            "Heavy office-loan defaults compel state regulators to seize one prominent regional bank on Friday afternoon.",
            "Anxious corporate treasurers shift uninsured deposits rapidly out of peer lenders burdened by bond writedowns, pushing adjacent banks into forced sales and receivership.",
            "Bank seizures strike four regional institutions inside ten days, shutting commercial credit across adjoining states.",
        ],
        "generic_stall": "Regional banking districts experience severe deposit migration and strained commercial lending capacity across local institutions.",
        "remedies": {
            "stabilize": "Quarantine impaired lenders inside bridge receiverships with bounded uninsured payout stages and central bank liquidity shielding healthy peer banks.",
            "backfire": "Port impaired-bank uninsured deposit books across surviving peer lenders with instant account migration shielding unbroken local payroll checking.",
            "mismatch": "Link commercial deposit rates to benchmark curves and lengthen institutional withdrawal notice terms so falling bond marks cool rapid exits.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Reinsurance Treaty Retrocession Network",
        "sentences": [
            "Specialty catastrophe syndicates distribute coastal storm exposure across layered retrocession treaties held by global peer reinsurers.",
            "An intense urban hurricane drains one lead underwriting syndicate's surplus capital completely within weeks of landfall.",
            "Drop-down clauses transfer all unpaid excess claims to secondary retrocessionaires running thin on rating headroom, sparking downgrades and treaty cancellations across peer carriers.",
            "Syndicate insolvencies strip coastal catastrophe underwriting capacity across global markets ahead of January renewal season.",
        ],
        "generic_stall": "Global catastrophe retrocession markets experience severe syndicate capital strain and disrupted excess-loss treaty coverage.",
        "remedies": {
            "stabilize": "Replace open drop-down guarantees with firm per-syndicate loss ceilings and segregated trust cells shielding surviving coastal retrocessionaires from collapse.",
            "backfire": "Bind surviving treaty retrocessionaires with proportional claim absorption across bankrupt lead syndicates supporting unbroken coastal reinsurance policy coverage.",
            "mismatch": "Set multi-year coastal underwriting rate floors and staggered reinsurance capital lockups so storm losses cool rapid institutional capital exits.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Commercial Paper Dealer Rollover Syndicate",
        "sentences": [
            "Large industrial corporations finance weekly payrolls by rolling thirty-day commercial paper through five primary investment dealer banks.",
            "Acute funding losses compel one major dealer to shut its commercial-paper underwriting desk abruptly on Monday morning.",
            "Orphaned corporate borrowers send maturing rollovers to four peer dealers stretched at inventory budgets, forcing two more desks to pull bids.",
            "Dealer exits sweep across the syndicate sequentially while investment-grade companies fail to roll short paper.",
        ],
        "generic_stall": "Short-term corporate commercial-paper desks experience severe inventory strain and declining weekly rollover liquidity.",
        "remedies": {
            "stabilize": "Cap emergency dealer inventory transfers firmly and open a central-bank paper purchase bridge shielding strained private underwriting desks from overload.",
            "backfire": "Assign departing dealer rollover obligations proportionally and bind surviving syndicate banks supporting unbroken private commercial-paper underwriting desks daily.",
            "mismatch": "Require corporate borrowers to hold multi-quarter backup credit lines and smooth money-fund redemption fees so higher spreads cool investor withdrawals.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Retail Payment Card Acquirer Settlement Network",
        "sentences": [
            "Regional merchant acquiring banks authorize storefront card swipes and settle retail deposits across shopping districts.",
            "Heavy holiday chargeback fraud pushes one mid-sized acquirer past capital floors during peak December sales.",
            "Network failover diverts the failed acquirer's December swipe volume to two backup processors stretched short of settlement credit, forcing each to freeze merchant payouts.",
            "Processor freezes topple regional retail chains while thousands of storefronts post cash-only signs.",
        ],
        "generic_stall": "Retail merchant payment-card acquirers face strained settlement capacity and disrupted daily storefront disbursements.",
        "remedies": {
            "stabilize": "Bound emergency merchant failover to verified spare credit headroom and settle failed-acquirer batches on phased payouts shielding backup processors.",
            "backfire": "Route emergency merchant failover via instant automatic migration across surviving backup processors retaining full December storefront swipe volume.",
            "mismatch": "Impose progressive daily chargeback reserve holds and rapid fraud-velocity pauses so rising retail losses cool acquirer capital drains.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Energy Utility Margin-Credit Bank Syndicate",
        "sentences": [
            "Regional electric utilities fund futures variation margin through credit lines syndicated across four specialized commodity banks.",
            "Winter natural-gas spikes prompt one European lender to exit North American commodity credit lines completely.",
            "Utilities shift daily margin borrowing to three peer banks crowded on energy lending books, prompting forced credit cuts across adjacent utilities.",
            "Lender pullbacks ripple across commodity banks sequentially while solvent utilities unwind power hedges at steep losses.",
        ],
        "generic_stall": "Wholesale energy-trading credit syndicates confront tight sector lending limits and disrupted utility margin financing.",
        "remedies": {
            "stabilize": "Cap emergency sector loan transfers firmly and route excess utility margin needs through a public liquidity bridge shielding surviving commodity banks.",
            "backfire": "Bind surviving commodity banks to assume departing-lender margin lines proportionally through syndicate transfer clauses supporting unbroken utility futures hedges.",
            "mismatch": "Accept physical generation plants as pledged futures collateral and install daily exchange price bands so gas spikes cool rapid utility margin calls.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Sovereign Bond Primary Dealer Auction Group",
        "sentences": [
            "Ten primary dealer banks split underwriting duties at biweekly sovereign treasury auctions during calm rate cycles.",
            "Steep bond-book losses force one major domestic dealer to surrender its primary-dealer underwriting charter abruptly.",
            "Auction rules assign the departing bank's underwriting quota to nine peer dealers carrying heavy treasury stock, prompting two more banks to quit.",
            "Dealer resignations thin auction participation sequentially while scheduled sovereign bond sales miss planned coverage.",
        ],
        "generic_stall": "Sovereign bond auction groups face shrinking dealer underwriting capacity and weakening primary tender coverage.",
        "remedies": {
            "stabilize": "Cap per-dealer quota reassignment firmly, scale scheduled auction amounts down orderly, and open direct pension bidding windows shielding surviving dealers.",
            "backfire": "Reassign departing primary-dealer quotas proportionally, hold scheduled auction amounts steady, and enforce mandatory underwriting clauses across surviving primary dealers.",
            "mismatch": "Lengthen sovereign debt maturities and post auction yield corridors across trading desks so climbing secondary yields cool quarterly borrowing expansion.",
        },
    },
    {
        "archetype": "A8_Cascading_Spillover",
        "subsystem": "Regional Grocery Wholesaler Trade-Credit Chain",
        "sentences": [
            "Independent grocery chains depend on three regional wholesalers for perishable runs backed by short trade credit.",
            "Debt insolvency shutters the biggest wholesaler abruptly, leaving eighty local supermarkets without scheduled dry-goods deliveries.",
            "Orphaned grocers move credit orders to two peer wholesalers pressed for working capital, draining warehouse lines inside two weeks.",
            "Wholesaler insolvencies topple regional distributors across adjoining counties while rural supermarkets face empty grocery aisles.",
        ],
        "generic_stall": "Regional grocery distribution networks experience working-capital strain and disrupted supermarket restocking across counties.",
        "remedies": {
            "stabilize": "Limit emergency store transfers to spare warehouse credit headroom and shift orphaned grocers to prepaid direct-vendor runs shielding surviving regional wholesalers.",
            "backfire": "Transfer full weekly credit orders for orphaned supermarkets via priority reassignment across surviving regional wholesalers ensuring full local grocery assortment.",
            "mismatch": "Require rolling weekly cash escrow deposits on volatile perishable contracts so early retail sales dips cool rapid supplier credit pulls.",
        },
    },
]
