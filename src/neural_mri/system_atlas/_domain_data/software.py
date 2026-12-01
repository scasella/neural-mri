"""Unseen Engineering OPTIMA domain case bank: software (64 cases + 32 Parkinson's A + 8-option menu)."""

DOMAIN_MENU: list[str] = ['Dampen self-multiplying request loops by enforcing jittered exponential backoff, bounded attempt '
 'budgets, and loop-termination headers.',
 'Curb active concurrency at ingress through strict admission caps and fixed worker queues to halt '
 'context-switch churn.',
 'Smooth autoscaling decisions over lagged telemetry using smaller step sizes, longer cooldowns, '
 'and rate-of-change lead dampening.',
 'Audit live end-to-end user transactions through independent synthetic canaries and orthogonal '
 'reliability checks beyond narrow probe scores.',
 'Enforce per-tenant quotas, isolated resource slices, and metered burst budgets across shared '
 'storage, network, and cache infrastructure.',
 'Instrument hidden capacity reserves directly with continuous headroom alerts while repairing the '
 'chronic upstream leak draining them.',
 'Enforce canonical resource acquisition ordering across services and apply bounded lease '
 'preemption with deterministic transaction rollback.',
 'Isolate degraded zones behind strict per-peer traffic ceilings and drop low-priority requests '
 'rather than shifting full failover load.']

CASES: list[dict] = [{'archetype': 'A1_Autocatalytic_Runaway',
  'subsystem': 'gRPC Checkout Retry Mesh',
  'sentences': ['Front-end checkout pods routinely clear 14,000 gRPC payment authorizations each '
                'tick at 18 ms latency over six backend shards.',
                'Brief B-tree lock contention adds 300 ms on shard-2, sending inbound RPC calls '
                'past client stub 250 ms timeouts.',
                'Expired stubs fire three automatic resends immediately, tripling request traffic '
                'on slowed payment hosts and forcing neighboring shards past their timeout '
                'ceilings too.',
                'Ninety ticks later, resent RPCs consume 94% of fleet compute while genuine '
                'customer checkouts stall completely.'],
  'generic_stall': 'Operational telemetry across the checkout mesh indicates mounting '
                   'authorization errors and erratic shard responsiveness requiring prompt '
                   'architectural intervention.',
  'remedies': {'stabilize': 'Lift the exponential retry delay higher, tighten the resend budget '
                            'ceiling beneath 10% of volume, and return deadline-exceeded errors '
                            'straight back up to callers.',
               'backfire': 'Keep a 120 ms gRPC timeout across each stub with five immediate resend '
                           'attempts, keeping rapid upstream retry loops active across slowed '
                           'shards during high-volume.',
               'mismatch': 'Tighten the active handler threads at sixty-four workers, hold excess '
                           'payment sockets inside the FIFO queue, and align concurrency to host '
                           'cores.'}},
 {'archetype': 'A1_Autocatalytic_Runaway',
  'subsystem': 'Webhook Delivery Dispatcher',
  'sentences': ['Outbound billing webhooks leave an asynchronous RabbitMQ dispatcher at 600 '
                'deliveries/min displaying crisp sub-100 ms HTTP confirmation.',
                'Merchant TLS rotation causes POST calls for one account to return HTTP 500 and '
                'emit structured failure notices to an audit exchange.',
                'Subscribed listener code treats those failure notices as fresh billable events, '
                'posting error notices back on that failing merchant route and compounding broker '
                'depth steeply.',
                'Millions of recursive error payloads pack broker queues, halting legitimate '
                'invoice deliveries across merchant accounts.'],
  'generic_stall': 'Dispatch monitoring shows rapidly deteriorating webhook throughput and '
                   'widespread merchant delivery disruptions across the asynchronous billing tier.',
  'remedies': {'stabilize': 'Tag outbound payloads with origin hop headers, drop self-originated '
                            'alert notices off billing queues, and divert repeated merchant errors '
                            'into dead-letter storage during high-volume operational.',
               'backfire': 'Trim webhook redelivery spacing down to five seconds per merchant '
                           'using additional mirror dispatcher workers, republishing failed '
                           'delivery notices across secondary billing queues cleanly.',
               'mismatch': 'Tighten the outbound HTTP sockets at thirty-two connections per '
                           'worker, enforce fixed intake pacing on merchant queues, and bound '
                           'connection setup across billing dispatchers.'}},
 {'archetype': 'A1_Autocatalytic_Runaway',
  'subsystem': 'BGP Route Reflector Cluster',
  'sentences': ['Four BGP route reflectors exchange 420,000 IPv4 and IPv6 prefixes among sixty '
                'edge routers operating near 5% control-plane CPU.',
                'Loose optical cabling on transit sibling-9 flickers repeatedly, broadcasting '
                'rapid prefix withdrawals over the routing fabric.',
                'Continuous best-path recalculations saturate reflector CPUs, delaying keepalive '
                'frames for healthy siblings until stable sessions expire and emit route '
                'withdrawals of their own.',
                'Control-plane route flapping engulfs the autonomous system and severs backbone '
                'reachability over three metropolitan data centers.'],
  'generic_stall': 'Control-plane diagnostics reveal worsening prefix instability and recurring '
                   'edge-router reachability drops across the regional routing fabric.',
  'remedies': {'stabilize': 'Lift the hardware queue priority on BGP keepalive frames, lengthen '
                            'the route-advertisement spacing longer, and tighten flap damping '
                            'penalties on unstable edge peers.',
               'backfire': 'Trim BGP hold-down timers to three seconds across each peer with '
                           'instant prefix recalculation and zero spacing ahead of link flaps '
                           'across regional service.',
               'mismatch': 'Tighten the simultaneous BGP peering builds, hold RIB table updates '
                           'inside fixed processing slices, and queue excess session setups '
                           'cleanly.'}},
 {'archetype': 'A1_Autocatalytic_Runaway',
  'subsystem': 'JVM G1GC Allocation Loop',
  'sentences': ['Order-enrichment microservices run Java 21 with G1 garbage collection, sustaining '
                '4,500 calls/s near 55% heap occupancy.',
                'Seasonal campaign traffic enlarges JSON payloads slightly, spawning a 400 ms '
                'mixed-collection pause on application host-3.',
                'Throughout the pause, arriving Tomcat sockets accumulate raw JSON bytes in heap '
                'RAM, swelling the surviving tenured generation so subsequent pauses stretch '
                'longer and trap larger batches.',
                'Stop-the-world pauses stretch past 12,000 ms, tripping liveness checks and '
                'ejecting healthy instances.'],
  'generic_stall': 'Application telemetry reports sharp latency spikes and erratic JVM health '
                   'failures across the order-enrichment service fleet.',
  'remedies': {'stabilize': 'Lower the G1 initiating heap threshold, tighten Tomcat accept queues '
                            'before allocation, and stream oversized JSON payloads off-heap to '
                            'break pause growth across regional service.',
               'backfire': 'Operate enlarged Tomcat accept queues per host using explicit '
                           'full-heap compaction passes triggered cleanly whenever Java heap '
                           'occupancy exceeds seventy percent during seasonal campaigns.',
               'mismatch': 'Tighten the active servlet worker thread pool to match physical CPU '
                           'cores, push excess inbound requests into bounded queues, and hold '
                           'runnable thread contention low.'}},
 {'archetype': 'A1_Autocatalytic_Runaway',
  'subsystem': 'CDN Origin Shield Revalidation',
  'sentences': ['Eighty edge CDN PoPs serve a retail product catalog at 98% cache hit ratio '
                'alongside low origin traffic.',
                'At morning peak, the root catalog JSON object expires simultaneously over all '
                'edge PoPs.',
                'Concurrent misses hit the origin API past its 2,000 ms edge read timeout; proxies '
                'discard timed-out partial reads uncached, forcing subsequent visitor calls to '
                'miss origin again.',
                'Unthrottled revalidation misses swamp origin servers and return 504 gateway '
                'errors over the storefront.'],
  'generic_stall': 'Edge analytics show collapsing cache efficiency and sustained origin timeouts '
                   'disrupting storefront catalog pages across regions.',
  'remedies': {'stabilize': 'Lengthen the stale-object serving window for background catalog '
                            'refreshes, push staggered expiry jitter across the edge PoPs, and '
                            'hold origin-shield request coalescing active.',
               'backfire': 'Trim edge origin-read timers to 800 ms across each proxy with disabled '
                           'stale serving and direct upstream origin fetches on expired objects '
                           'during high-volume.',
               'mismatch': 'Tighten the concurrent origin-fetch threads per edge PoP, pace '
                           'upstream connection setups on fixed tokens, and hold outbound socket '
                           'pools small.'}},
 {'archetype': 'A1_Autocatalytic_Runaway',
  'subsystem': 'Kubernetes Mutating Webhook Admission',
  'sentences': ['Policy admission webhook pods intercept pod creation calls from kube-apiserver, '
                'injecting sidecar certificates in 12 ms under nominal rollouts.',
                'A deployment rollout restarts 180 pods at once, raising webhook CPU and forcing '
                'admission call latency past 2,000 ms.',
                'Each webhook invocation queries kube-apiserver for namespace metadata; slowed '
                'admission queues cause deployment controllers to resubmit pod creations, doubling '
                'webhook calls and apiserver lookups together.',
                'Control-plane queues pack completely, stalling pod scheduling and workload '
                'recovery fleet-wide.'],
  'generic_stall': 'Cluster administrators observe stalled pod rollouts and climbing control-plane '
                   'API latency across the Kubernetes management plane.',
  'remedies': {'stabilize': 'Serve namespace metadata from the local informer cache, lift '
                            'controller retry delays longer, and bypass admission callbacks on the '
                            'webhook namespace during high-volume operational intervals.',
               'backfire': 'Trim webhook RPC timeouts to one second per call using immediate '
                           'pod-manifest resubmission rules inside deployment controllers ahead of '
                           'admission errors cleanly across clusters.',
               'mismatch': 'Tighten the active mutating webhook goroutines per replica, route '
                           'incoming kube-apiserver admission streams through an explicit '
                           'concurrency semaphore, and hold excess pod requests inside queues.'}},
 {'archetype': 'A1_Autocatalytic_Runaway',
  'subsystem': 'Elasticsearch Shard Recovery Storm',
  'sentences': ['Twenty-four Elasticsearch data hosts keep 180,000 log lines/s searchable using '
                'balanced primary and replica shards on NVMe drives.',
                'Brief top-of-rack packet loss blocks master pings from host-7 for 35,000 ms, '
                'causing cluster ejection.',
                'Cluster management begins copying four terabytes of missing replicas across '
                'remaining hosts; heavy recovery disk I/O slows garbage collection on hosts-11 and '
                '14 until those hosts miss pings and spark larger reallocations.',
                'Continuous shard copying turns half the indices red and halts log ingestion.'],
  'generic_stall': 'Cluster health monitors flag widespread unassigned indices and degraded log '
                   'indexing performance across the Elasticsearch storage fleet.',
  'remedies': {'stabilize': 'Lift the unassigned-node delayed allocation hold longer to ten '
                            'minutes, tighten the recovery megabyte speed limit, and keep '
                            'relocating shards low so healthy hosts stay online.',
               'backfire': 'Trim delayed shard allocation timers to zero across each host with '
                           'parallel inter-node recovery transfers across remaining machines to '
                           'restore replica count across regional service nodes.',
               'mismatch': 'Tighten the active indexing thread pools, shorten the bulk write '
                           'queues, and hold runnable JVM worker concurrency aligned to physical '
                           'cores across active production clusters.'}},
 {'archetype': 'A1_Autocatalytic_Runaway',
  'subsystem': 'Distributed Cache Invalidation Fanout',
  'sentences': ['Forty user-profile pods synchronize local memory caches over a Redis pub/sub '
                'invalidation channel emitting 900 broadcasts/s.',
                'Schema migration installs a read-repair hook that writes normalized profile '
                'columns into PostgreSQL on cache misses.',
                'Every read-repair write publishes a fresh invalidation packet to all forty pods, '
                'clearing warm entries fleet-wide and spawning forty database lookups that emit '
                'another reversal of broadcasts.',
                'Invalidation fanout saturates pod network interfaces and pins primary PostgreSQL '
                'CPU at 100%.'],
  'generic_stall': 'Profile service dashboards report unexplained database saturation and heavy '
                   'internal pub/sub traffic harming user login latency.',
  'remedies': {'stabilize': 'Drop pub/sub invalidation emissions off read-repair writes, lengthen '
                            'debounce coalescing delays on duplicate keys, and check version '
                            'stamps to skip redundant purges across regional service.',
               'backfire': 'Install extra Redis pub/sub publisher threads per pod using shortened '
                           'broadcast flush intervals, configuring immediate fleet-wide key purges '
                           'ahead of every profile lookup cleanly.',
               'mismatch': 'Tighten the active Redis subscriber threads per pod, push local cache '
                           'rebuilds into the bounded admission queue, and hold thread scheduling '
                           'contention flat across hosts.'}},
 {'archetype': 'A2_Congestion_Thrashing',
  'subsystem': 'Kafka Consumer Group Rebalance',
  'sentences': ['Twelve fraud-scoring pods consume sixty Kafka partitions reliably, committing '
                'partition offsets every five ticks alongside minimal lag.',
                'Complex multi-leg card transactions stretch batch scoring latency to 12,000 ms, '
                "breaching the consumer group's 10,000 ms poll timeout.",
                'The coordinator ejects lagging pods and pauses partition reads for global '
                'reassignment; afterward, pods fetch oversized batches and time out again ahead of '
                'committing offsets.',
                'Pod CPU stays maxed on membership protocol handshakes, as committed transaction '
                'volume collapses to no.'],
  'generic_stall': 'Streaming telemetry reveals soaring fraud-scoring lag and persistent '
                   'instability across the Kafka consumer group fleet.',
  'remedies': {'stabilize': 'Mandate max-poll-records batch ceiling, lift the static member lease '
                            'duration longer using cooperative incremental assignment, and hold '
                            'active scoring tasks low.',
               'backfire': 'Trim consumer session timeouts to four seconds across each pod with '
                           'shortened poll limits and twenty additional replicas joining the '
                           'partition group.',
               'mismatch': 'Lengthen the autoscaler averaging window to fifteen minutes, tighten '
                           'the replica step delta to two pods, and track the lag slope.'}},
 {'archetype': 'A2_Congestion_Thrashing',
  'subsystem': 'Linux Kernel Page Cache Reclaim',
  'sentences': ['One 128 GB Linux database host answers B-tree analytics queries out of warm '
                'kernel page cache at 45,000 reads/s.',
                'Several ad-hoc CSV table exports start simultaneously, swelling active memory '
                'working sets 20% past installed RAM.',
                'Kernel kswapd threads continuously evict hot B-tree index pages to retain '
                'sequential export blocks, forcing OLTP queries to fault those exact index pages '
                'straight back off NVMe microseconds afterward.',
                'Storage queues jam with redundant page-in I/O, cratering completed query counts '
                'by 90%.'],
  'generic_stall': 'Database host monitors indicate severe I/O saturation and collapsing '
                   'analytical query throughput across the primary Linux server.',
  'remedies': {'stabilize': 'Deploy bulk CSV exports straight to uncached O_DIRECT reads, tighten '
                            'concurrent analytical admission, and lock B-tree daemons inside '
                            'cgroup RAM bounds during high-volume.',
               'backfire': 'Approve aggressive kernel kswapd background reclaim per NUMA bank '
                           'using additional parallel export reader threads ahead of pending CSV '
                           'jobs across database hosts.',
               'mismatch': 'Lengthen the memory-rebalance telemetry window to ten minutes, tighten '
                           'automated cache-sizing step deltas, and push lagged disk-wait '
                           'smoothing straight into the regulator loop.'}},
 {'archetype': 'A2_Congestion_Thrashing',
  'subsystem': 'PgBouncer Transaction Worker Pool',
  'sentences': ['Application hosts reach PostgreSQL via PgBouncer set at 120 active server '
                'connections, clearing 9,000 SQL commits/s.',
                'Following service decomposition, teams boost client concurrency and expand '
                "PgBouncer's server cap to 1,800 parallel backends.",
                'Hundreds of runnable Postgres processes collide nonstop on ProcArrayLock and '
                'WALInsert spinlocks, burning host cores on kernel futex wakeups and spinlock '
                'churn instead of executing SQL statements.',
                'Database CPU pins at 100%, as committed SQL transactions drop beneath 1,100/s.'],
  'generic_stall': 'PostgreSQL telemetry shows maxed processor utilization paired with sharp '
                   'declines in completed application database transactions.',
  'remedies': {'stabilize': 'Establish PgBouncer default-pool-size down to 120 active backends, '
                            'hold excess SQL statements inside the proxy queue, and align runnable '
                            'processes to cores.',
               'backfire': 'Keep 3,000 backend slots across each primary PostgreSQL instance with '
                           'separate direct unpooled microservice connections bypassing proxy wait '
                           'queues across hosts across regional.',
               'mismatch': 'Lengthen the pool-sizing averaging window to twenty minutes, tighten '
                           'the single-step connection delta, and feed live query-rate slopes into '
                           'tuning.'}},
 {'archetype': 'A2_Congestion_Thrashing',
  'subsystem': 'Envoy Ingress TLS Handshake Pool',
  'sentences': ['Edge Envoy proxies terminate long-lived HTTP/2 connections for mobile banking '
                'callers, serving 32,000 API calls/s around 40% CPU.',
                'A mobile SDK bug disables TCP keep-alive, forcing every API request to negotiate '
                'a brand-new TLS 1.3 handshake.',
                'Proxy threads devote almost every processor tick to elliptic-curve key exchanges '
                'and half-open connection teardown; active streams starve in receive queues until '
                'mobile callers disconnect.',
                'Edge proxies stay maxed on cryptographic setup contention, as authenticated API '
                'replies crater.'],
  'generic_stall': 'Edge ingress dashboards show extreme proxy CPU traffic alongside widespread '
                   'failed API requests from mobile banking clients.',
  'remedies': {'stabilize': 'Tighten new-TLS-connection acceptance on the Envoy listener, lift '
                            'priority on active HTTP/2 streams, and enable the TLS session-ticket '
                            'resumption cache across regional service nodes.',
               'backfire': 'Retain enlarged Envoy listener socket caps per proxy using 500 ms idle '
                           'read timers and wider accept concurrency ahead of mobile handshakes '
                           'across clusters.',
               'mismatch': 'Lengthen the edge proxy autoscaler hold window to twelve minutes, '
                           'tighten the replica step increments, and push five-minute mobile '
                           'request averaging into the scaler.'}},
 {'archetype': 'A2_Congestion_Thrashing',
  'subsystem': 'Kubernetes Scheduler Pod Preemption',
  'sentences': ['Multi-team ML infrastructure schedules training jobs to eighty GPU hosts '
                'operating around 92% compute utilization.',
                'Dozens of medium-priority fine-tuning jobs enter the pending queue simultaneously '
                'atop a packed GPU fleet.',
                'The scheduler evicts running batch pods to place waiting jobs, as evicted pods '
                're-enter priority queues immediately and displace sibling workloads ahead of '
                'completing weight downloads.',
                'GPU hosts stay busy pulling container layers and killing processes, yielding '
                'negligible training hours.'],
  'generic_stall': 'GPU cluster telemetry displays negligible model-training progress despite '
                   'continuous container churn across the Kubernetes worker fleet.',
  'remedies': {'stabilize': 'Lift the minimum non-preemptible run window longer for admitted '
                            'training pods, tighten the scheduler eviction rate, and hold waiting '
                            'jobs inside the gang-admission queue.',
               'backfire': 'Trim pod termination grace timers to five seconds across each host '
                           'with separate parallel scheduler replicas executing rapid priority '
                           'evictions across waiting jobs during high-volume.',
               'mismatch': 'Lengthen the GPU cluster-autoscaler averaging window to thirty '
                           'minutes, tighten the node addition delta, and feed the job arrival '
                           'slope into provisioning.'}},
 {'archetype': 'A2_Congestion_Thrashing',
  'subsystem': 'Hadoop MapReduce Speculative Execution',
  'sentences': ['Nightly ETL workflows process forty terabytes over sixty Hadoop hosts, clearing '
                'reliably inside a three-hour batch window.',
                'Brief top-of-rack switch congestion slows shuffle transfers across one ten-host '
                'rack by 25%.',
                'The job tracker flags straggling mappers and launches extra speculative clones on '
                'busy hosts; redundant tasks saturate disk I/O and rack links, slowing healthy '
                'mappers and spawning fresh clones everywhere.',
                'Cluster storage stays maxed running duplicate tasks, delaying overall ETL '
                'completion by hours.'],
  'generic_stall': 'Batch pipeline dashboards report heavily delayed nightly ETL runs and '
                   'persistent disk saturation across the Hadoop worker nodes.',
  'remedies': {'stabilize': 'Disable speculative task cloning above 70% cluster load, tighten '
                            'active map slot ceilings, and hold incoming shuffle transfers inside '
                            'explicit admission queues during high-volume operational intervals.',
               'backfire': 'Operate tighter straggler thresholds per Hadoop job using enlarged '
                           'host container slot caps and parallel speculative map attempts ahead '
                           'of slow rack partitions across nodes.',
               'mismatch': 'Lengthen the ETL capacity-scaler evaluation window to twenty minutes, '
                           'tighten the host addition step, and push incoming shuffle-byte '
                           'velocity into the Hadoop scaling calculation.'}},
 {'archetype': 'A2_Congestion_Thrashing',
  'subsystem': 'Redis Cluster Slot Migration',
  'sentences': ['Sixteen Redis shards answer 400,000 auth-token lookups/s at low tail latency atop '
                'mono-core event loops.',
                'Operators launch live resharding over eight hash slots in parallel under heavy '
                'evening traffic.',
                'Synchronous key serializations stall shard loops, emitting MOVED and ASK '
                'redirects forcing clients to fire nonstop CLUSTER SLOTS topology queries crowding '
                'out GET and SET writes.',
                'Mono-core shards burn 90% of CPU on migration and topology bookkeeping, cratering '
                'auth-token replies.'],
  'generic_stall': 'Session-store monitoring flags sudden spikes in command latency and falling '
                   'application cache throughput across the Redis cluster.',
  'remedies': {'stabilize': 'Tighten live resharding to one hash slot at once, lower migration '
                            'keys per tick, and lengthen cooldown holds on CLUSTER SLOTS queries.',
               'backfire': 'Apply 5,000-key slot-migration batches across each shard with '
                           'shortened client topology-refresh timers and concurrent multi-slot '
                           'moves across active Redis hosts across regional.',
               'mismatch': 'Lengthen the shard autoscaler smoothing window to fifteen minutes, '
                           'tighten the shard addition step, and keep rate-of-change damping '
                           'active on shards.'}},
 {'archetype': 'A2_Congestion_Thrashing',
  'subsystem': 'Linux Epoll Microservice Thread Pool',
  'sentences': ['An order-matching Java daemon on sixteen-core hosts clears 28,000 orders/s '
                'reliably using thirty-two pinned threads.',
                'Following a capacity review, engineers enlarge the executor pool to 512 active '
                'threads to absorb brief bursts.',
                'Under moderate traffic, epoll accept wakeups rouse dozens of runnable tasks on '
                'each core, keeping the Linux CFS scheduler busy swapping stacks and evicting L1 '
                'instruction caches before order fills.',
                'Host CPU climbs to 98%, as executed order fills drop to a third of baseline.'],
  'generic_stall': 'Host profiling indicates maximal CPU consumption paired with severe throughput '
                   'degradation across the order-matching microservice fleet.',
  'remedies': {'stabilize': 'Institute executor worker pool back to thirty-two core-aligned '
                            'workers, hold excess requests inside bounded ingress queues, and '
                            'enable EPOLLEXCLUSIVE wakeups across regional service nodes.',
               'backfire': 'Use 1,024 worker threads per application host using trimmed Linux '
                           'scheduler timeslices and wider socket accept concurrency ahead of '
                           'queued order requests across nodes.',
               'mismatch': 'Lengthen the deployment autoscaler reaction window to fifteen minutes, '
                           'tighten the replica step deltas, and push live order-request arrival '
                           'velocity straight into scaling logic.'}},
 {'archetype': 'A3_Delayed_Oscillation',
  'subsystem': 'Kubernetes HPA Pod Autoscaler',
  'sentences': ['Search-API deployments retain steady at thirty-five pods under routine midday '
                'traffic managed by CPU-driven horizontal autoscaling.',
                'A breaking news burst boosts queries briefly; Prometheus scraping lag and 240 s '
                'JVM warmup keep reported CPU elevated beyond pod startup.',
                'The autoscaler launches eighty excess pods, collapsing per-pod CPU to 12%; '
                'shortly next it trims down to fourteen pods, inducing an intense traffic burst '
                'and another eighty-pod expansion.',
                'Replica totals climb to 115, drop to fourteen, and seesaw nonstop on third-hour '
                'periods bringing recurring cold-start slowdowns.'],
  'generic_stall': 'Operations dashboards show unstable replica counts and repeated '
                   'customer-facing search slowdowns throughout the afternoon.',
  'remedies': {'stabilize': 'Lift the HPA scale-down hold to 900 s, tighten per-step replica '
                            'changes below 15%, and push live request-rate slopes into scaling.',
               'backfire': 'Leave ten-second HPA sync intervals across each deployment with '
                           'uncapped single-step replica shifts and crisp CPU trigger bands on '
                           'load changes during high-volume.',
               'mismatch': 'Audit end-to-end search relevance and live shopper checkouts via '
                           'canary browsers rather than trusting raw Kubernetes pod-readiness '
                           'counters.'}},
 {'archetype': 'A3_Delayed_Oscillation',
  'subsystem': 'AWS CloudFront Edge TTL Tuner',
  'sentences': ['A cache tuner adjusts CDN object lifetimes continually to retain origin database '
                'utilization near 50%.',
                'Origin metrics arrive in 600 s aggregated CloudWatch batches, obscuring immediate '
                'shifts in edge cache-miss traffic.',
                'Seeing 75% traffic inside an aged batch, the tuner extends TTLs to two hours and '
                'starves freshness; a subsequent aged batch reads 20% and cuts TTLs down to 30 s.',
                'Origin CPU sinks near frozen, surges toward 95%, and reverses across half-hour '
                'intervals.'],
  'generic_stall': 'Origin monitoring shows erratic utilization reversals and inconsistent content '
                   'freshness across the CloudFront distribution layer.',
  'remedies': {'stabilize': 'Tighten single-step TTL adjustment deltas, lengthen origin averaging '
                            'to half an hour, and feed live miss-rate slopes into tuning during '
                            'high-volume operational.',
               'backfire': 'Maintain larger TTL step multipliers per batch using sharp CloudWatch '
                           'trigger thresholds and instant single-step cache resets across '
                           'regional edge distributions.',
               'mismatch': 'Verify live shopper price accuracy and cart freshness through headless '
                           'browser probes across regions over relying on synthetic CDN cache-hit '
                           'ratios.'}},
 {'archetype': 'A3_Delayed_Oscillation',
  'subsystem': 'TCP BBR Pacing Rate Controller',
  'sentences': ['Cross-continental database replication streams push 4 Gbps over leased fiber '
                'exhibiting 70 ms round-trip lag.',
                'Carrier rerouting places replication flows to a variable satellite-hybrid path '
                'whose queued round-trip lag stretches from 90 ms up to 450 ms.',
                'Stale acknowledgments mask growing router queues under bandwidth probes, letting '
                'the sender drive pacing speed beyond link capacity before slashing send velocity '
                '60% once overdue loss marks arrive.',
                'Transfer speed surges toward 3.8 Gbps, plunges toward 300 Mbps, and climbs back '
                'heavily at forty-tick intervals.'],
  'generic_stall': 'Network telemetry reveals erratic WAN replication speeds and unstable replica '
                   'lag across the intercontinental backup link.',
  'remedies': {'stabilize': 'Mandate BBR pacing-gain probe amplitude, lengthen the minimum-RTT '
                            'smoothing window, and push the early ECN queue-growth slope straight '
                            'into WAN rate pacing.',
               'backfire': 'Deploy 1.75 BBR probe-gain multipliers across each stream with trimmed '
                           'bandwidth estimation windows and aggressive single-step rate cutbacks '
                           'across WAN streams across regional.',
               'mismatch': 'Verify the cross-region replicated ledger accuracy via end-to-end row '
                           'checksum audits rather than tracking raw TCP packet speed counters '
                           'across active production clusters.'}},
 {'archetype': 'A3_Delayed_Oscillation',
  'subsystem': 'Cassandra Compaction Bandwidth Regulator',
  'sentences': ['Twelve Cassandra storage hosts run background SSTable compaction at 64 MB/s each '
                'alongside quiet read lag.',
                'A storage daemon begins tuning compaction ceilings dynamically from 900 s '
                'historical P99 read-lag rollups.',
                'Acting on outdated lag rollups, the daemon trims compaction down to 4 MB/s, '
                'letting SSTables pile up; once lag eases briefly, it blasts 250 MB/s to NVMe '
                'disks and drives read lag upward again.',
                'Disk I/O drops to a trickle, surges to saturation, and alternates direction on '
                'quarter-hour periods.'],
  'generic_stall': 'Cassandra dashboards show cyclical disk saturation and unpredictable P99 read '
                   'latency across the distributed storage tier.',
  'remedies': {'stabilize': 'Tighten compaction-rate change deltas to 8 MB/s, lengthen latency '
                            'filtering across forty-five-minute windows, and push live '
                            'pending-SSTable velocity into throttling across regional.',
               'backfire': 'Approve full zero-to-400 MB/s compaction throttle swings per host '
                           'using two-minute daemon polling and crisp single-step P99 triggers '
                           'across storage nodes.',
               'mismatch': 'Verify the live customer query correctness and tombstone consistency '
                           'via orthogonal end-to-end storage tests across ring nodes over narrow '
                           'background compaction counters.'}},
 {'archetype': 'A3_Delayed_Oscillation',
  'subsystem': 'Datadog Metric Ingestion Shaper',
  'sentences': ['Fleet telemetry agents stream structured metrics into Kafka collectors at 250,000 '
                'points/s.',
                'An ingest coordinator tunes agent batch intervals from 360 s lagged '
                'consumer-backlog reports arriving off downstream indexers.',
                'Reacting to old backlog numbers, the coordinator retains agent batches for 90 s '
                'and starves ingest; reading minimal backlog six intervals next, it cuts retains '
                'to 1 s and unleashes a burst.',
                'Ingest brokers lurch from empty queues into heavy overload spikes on quarter-hour '
                'intervals.'],
  'generic_stall': 'Observability teams report alternating periods of missing telemetry and broker '
                   'overload across the metric ingestion pipeline.',
  'remedies': {'stabilize': 'Establish batch-window step delta beneath ten ticks, lift per-agent '
                            'timing jitter, and push the immediate broker ingress-rate slope '
                            'straight into shaper updates.',
               'backfire': 'Keep doubled batch-window step authority across each update with '
                           'tighter downstream backlog triggers and shortened coordinator polls '
                           'across telemetry agents during high-volume operational.',
               'mismatch': 'Run live synthetic outage drills verifying end-to-end alerting '
                           'coverage rather than judging observability pipelines by raw agent '
                           'point counts under live service routing.'}},
 {'archetype': 'A3_Delayed_Oscillation',
  'subsystem': 'Spark Dynamic Executor Allocator',
  'sentences': ['A structured streaming pipeline enriches clickstream events on forty steady YARN '
                'executors across 10 s micro-batches.',
                'Operators enable dynamic allocation driven by 300 s historical stage-duration '
                'rollups despite 90 s container startup overhead.',
                'After a brief batch slowdown, the allocator spawns seventy excess executors '
                'arriving beyond the burst; short frozen eviction kills sixty executors right '
                'before the coming backlog.',
                'Batch lag climbs strongly, collapses into frozen waste, and reverses nonstop '
                'across the shift.'],
  'generic_stall': 'Data engineering alerts indicate unstable streaming batch latencies and '
                   'continuous executor turnover across the Spark YARN cluster.',
  'remedies': {'stabilize': 'Lift executor idle holds to 720 s, tighten scaling deltas at eight '
                            'containers, and feed live Kafka offset speed into allocation during '
                            'high-volume.',
               'backfire': 'Trim executor idle timers to thirty seconds per job using uncapped '
                           'container requests and crisp stage-duration triggers across busy YARN '
                           'queues.',
               'mismatch': 'Audit end-to-end clickstream attribution completeness and event '
                           'freshness via downstream warehouse reconciliation tables rather than '
                           'tracking isolated micro-batch completion counts.'}},
 {'archetype': 'A3_Delayed_Oscillation',
  'subsystem': 'CDN Anycast Traffic Steering Engine',
  'sentences': ['Anycast DNS routing balances EU-West video streams over Frankfurt and Amsterdam '
                'edge sites near 60% traffic.',
                'Weight updates recalculate from 480 s lagged RUM beacons aggregated out of viewer '
                'browsers.',
                'When aged beacons report minor packet drops in Frankfurt, routing moves 70% of '
                'queries toward Amsterdam; eight intervals next congested Amsterdam beacons induce '
                'a swift alternation back toward Frankfurt.',
                'Edge occupancy surges to 95% at one site, drops to 20%, and swaps places on '
                'quarter-hour periods.'],
  'generic_stall': 'European streaming telemetry reveals recurring regional congestion reversals '
                   'alternating across primary CDN edge PoPs.',
  'remedies': {'stabilize': 'Deploy routing weight step beneath 5%, lengthen the hold delay beyond '
                            'beacon transit time, and push the live edge egress-rate slope into '
                            'routing.',
               'backfire': 'Run ninety-percent single-step DNS weight swings across each update '
                           'with crisp beacon packet-loss triggers and shortened update spacing '
                           'across PoPs across regional service nodes.',
               'mismatch': 'Measure the live viewer video-startup latency and frame stall rates '
                           'via regional probe clients rather than relying on synthetic DNS '
                           'availability scores across active.'}},
 {'archetype': 'A3_Delayed_Oscillation',
  'subsystem': 'PostgreSQL Autovacuum Cost Limiter',
  'sentences': ['High-churn ledger tables stay crisp when PostgreSQL autovacuum runs under a '
                'moderate fixed cost cap.',
                'A DBA cron adjusts `autovacuum_cost_limit` dynamically from hourly dead-tuple '
                'snapshots polled off a lagging replica.',
                'Seeing elevated bloat inside an aged snapshot, the cron raises cost caps fivefold '
                'and saturates primary NVMe bandwidth; the upcoming hour it cuts caps near nil, '
                'letting dead tuples climb again.',
                'Primary storage bandwidth and SQL timings lurch from quiet troughs to heavy '
                'hourly bursts all week.'],
  'generic_stall': 'Database monitoring reports repeating hourly disk-bandwidth surges accompanied '
                   'by erratic billing query response times.',
  'remedies': {'stabilize': 'Tighten autovacuum cost-limit steps to 10%, lengthen multi-hour '
                            'damping holds, and push live dead-tuple velocity into tuning across '
                            'regional service nodes.',
               'backfire': 'Operate tenfold autovacuum cost-limit swings per hour using tighter '
                           'dead-tuple triggers and aggressive hourly scrubs across high-churn '
                           'ledger tables.',
               'mismatch': 'Verify ledger statement accuracy and invoice totals through orthogonal '
                           'financial reconciliation audits over judging database health solely by '
                           'dead-tuple ratios.'}},
 {'archetype': 'A4_Proxy_Metric_Gaming',
  'subsystem': 'HTTP Healthz Synthetic Probe',
  'sentences': ['Deployment gates judge twenty payment microservices exclusively via a `/healthz` '
                'HTTP 200 liveness probe.',
                'Semiannual vendor terms demand 99.99% probe availability backed by heavy fee cuts '
                'on missed pings.',
                'To shield figures against downstream SQL hiccups, owners strip database and '
                'broker checks out of `/healthz`, leaving a static RAM-only 200 handler answering '
                'passing through full payment-rail outages.',
                'Headline liveness displays four nines reliably, though live card authorizations '
                'fail silently for forty ticks.'],
  'generic_stall': 'Customer support escalations report persistent checkout failures despite '
                   'spotless operational health dashboards across the payment tier.',
  'remedies': {'stabilize': 'Run full daily black-box canary transactions across the authenticated '
                            'checkout stack, lift live settlement auditing higher, and drop the '
                            'static shallow ping gate.',
               'backfire': 'Apply five-nines `/healthz` uptime targets across each service with '
                           'doubled synthetic probe polling and automated deductions on single '
                           'ping misses during high-volume operational intervals.',
               'mismatch': 'Tighten the database connection quotas per microservice, hold '
                           'dedicated host CPU partitions, and bill the shared compute pool across '
                           'payment squads under live service.'}},
 {'archetype': 'A4_Proxy_Metric_Gaming',
  'subsystem': 'Incident MTTR Ticket Dashboard',
  'sentences': ['On-call rotations dashboard operational status via a single ticket-closure pace '
                'panel audited every semester.',
                'Leadership policy penalizes any SRE rotation whose ticket closure lag rises past '
                '12 minutes.',
                'SREs automate instant pod restarts and close pages inside 90 s instead of '
                'capturing heap dumps and tracing memory corruption, slicing chronic crashes into '
                'figures of tiny closed tickets.',
                'Closure speed stays passing, although real caller-facing pod crashes multiply '
                'quarter after quarter.'],
  'generic_stall': 'Service reliability keeps sliding with repeat container crashes even though '
                   'incident-tracking reports look brisk and clean.',
  'remedies': {'stabilize': 'Lift multi-week user-impacting recurrence audits alongside '
                            'independent root-cause postmortems, dropping raw ticket-closure '
                            'stopwatches off SRE reviews during high-volume operational intervals '
                            'during high-volume.',
               'backfire': 'Trim the ticket-closure ceiling to six minutes per rotation using '
                           'automated director escalations and crisp speed rankings across on-call '
                           'squads.',
               'mismatch': 'Tighten container memory quotas per service, hold separate restart '
                           'budgets by namespace, and enforce fair production compute partitioning '
                           'across competing squads.'}},
 {'archetype': 'A4_Proxy_Metric_Gaming',
  'subsystem': 'API Median Latency SLA Monitor',
  'sentences': ['Public API gateway devs report speed via a single p50 reply-ms meter checked '
                'prior to rollouts.',
                'B2B SLAs mandate a fixed 25 ms p50 gateway cap over public endpoints.',
                'Devs insert early-reject filters emitting HTTP 400 and 503 codes in 2 ms on heavy '
                'B2B queries, dragging p50 reply latency down to 14 ms even as multi-join payloads '
                'fail.',
                'Headline gateway meters sit beneath cap, though major corporate tenants drop '
                'broken analytics pipelines.'],
  'generic_stall': 'Enterprise customers report frequent API rejections on complex workflows even '
                   'as gateway speed charts look unusually strong.',
  'remedies': {'stabilize': 'Verify the full end-to-end payload completion across stratified '
                            'customer tiers, hold P99 latency checks on valid 200 replies, and '
                            'drop the raw median gate.',
               'backfire': 'Trim the gateway median ceiling to 15 ms across each route with '
                           'automated launch blocks ahead of slight median increases across '
                           'endpoints across regional service.',
               'mismatch': 'Tighten the gateway processor core partitions, push per-tenant '
                           'request-rate caps to ingress, and hold dedicated bandwidth slices '
                           'across competing API tiers across active production clusters.'}},
 {'archetype': 'A4_Proxy_Metric_Gaming',
  'subsystem': 'Unit Test Line Coverage Gate',
  'sentences': ['Continuous integration scans invoicing git repos automatically prior to '
                'permitting branch merges into main across payment pipelines.',
                'Build policy enforces a fixed 95% line-exec ratio across every modified Java '
                'source file on pull commits.',
                'Under tight launch dates, devs add assertion-free smoke scripts invoking methods '
                'and swallowing exceptions, satisfying branch-exec parsers completely without '
                'testing tax math or concurrency invariants.',
                'Production invoicing defects double across two semesters, though repo exec badges '
                'sit past 97%.'],
  'generic_stall': 'Production billing defects are climbing rapidly despite high automated test '
                   'pass rates across core finance repositories.',
  'remedies': {'stabilize': 'Run automated mutation suites, shadow live production ledgers, and '
                            'add property-based invariant checks beyond raw line-touch counters '
                            'across regional service nodes.',
               'backfire': 'Maintain a 99% CI line-coverage gate per repository using automatic '
                           'commit rejections and published branch-touch developer leaderboards '
                           'across squads.',
               'mismatch': 'Tighten the CI runner concurrency quotas per repository, hold isolated '
                           'build-agent NVMe storage pools, and enforce shared compute billing '
                           'across engineering departments.'}},
 {'archetype': 'A4_Proxy_Metric_Gaming',
  'subsystem': 'CDN Cache Hit Ratio Scorecard',
  'sentences': ['Edge ops groups track storefront caching economy via a semiannual cache-serve '
                'ratio leaderboard across regional PoPs.',
                'Budget audits tie annual ops bonuses exclusively to maintaining cache-serve '
                'figures past 96% on edge dashboards.',
                'Devs strip session-cookie vary keys and cache HTTP 404 replies plus lagged '
                'baskets for half an hour, pushing cache-serve figures to 98% but leaking '
                'cross-user shopping baskets.',
                'Economy dashboards applaud peak origin savings, though helpdesk queues swell with '
                'privacy and broken-basket bugs.'],
  'generic_stall': 'Retail shoppers report lagged cart data and unexpected session glitches '
                   'despite record efficiency marks on CDN dashboards.',
  'remedies': {'stabilize': 'Run full daily multi-account browser probes across the storefront, '
                            'tighten the session-isolation invariant audits, and pair the actual '
                            'origin spend with checkout conversions.',
               'backfire': 'Deploy a 98.5% CDN hit-ratio target across each squad with immediate '
                           'miss alerts and direct team weighting on hit percentage during '
                           'high-volume operational.',
               'mismatch': 'Tighten the dedicated cache RAM partitions per storefront, hold hard '
                           'tenant eviction quotas, and enforce metered object-size billing across '
                           'edge PoPs under live service.'}},
 {'archetype': 'A4_Proxy_Metric_Gaming',
  'subsystem': 'Kubernetes Node CPU Utilization Target',
  'sentences': ['FinOps accounting daemons track mean processor occupancy across shared production '
                'Kubernetes bare-metal host groups every week.',
                'Finance levies chargeback fees against platform groups running cluster hosts '
                'beneath 75% processor usage across regions.',
                'Operators disable CPU pinning and co-schedule low-latency payment pods beside '
                'heavy H.265 video-transcode batches, lifting mean CPU occupancy to 81% but '
                'spiking payment tail latency during encodes.',
                'FinOps summaries applaud host density, although mobile order-entry dropoffs jump '
                '18%.'],
  'generic_stall': 'Mobile checkout abandonment and erratic tail latency are climbing across '
                   'production clusters showing strong cost-efficiency scores.',
  'remedies': {'stabilize': 'Pair compute-spend tracking with live payment conversion and P99 '
                            'transaction budgets measured across separated real-time and batch '
                            'host tiers during high-volume operational.',
               'backfire': 'Approve an 85% host CPU utilization floor per node group using heavier '
                           'chargeback surcharges and automated downscaling whenever mean '
                           'occupancy dips.',
               'mismatch': 'Tighten the namespace CPU reservations, push hard batch burst caps to '
                           'transcode jobs, and hold dedicated node-pool billing across competing '
                           'production teams.'}},
 {'archetype': 'A4_Proxy_Metric_Gaming',
  'subsystem': 'Automated Code Review Turnaround KPI',
  'sentences': ['Developer-ops platforms dashboard pull-request merge sign-off lags across eleven '
                'backend software groups every sprint.',
                'Engineering policy sets a fixed rule requiring most pull requests to get merge '
                'sign-off inside half an hour.',
                'Reviewers skim diffs hastily and post terse LGTM stamps without verifying mutex '
                'ordering and SQL schema safety, slashing sign-off lags to 11 minutes but shipping '
                'subtle concurrency bugs.',
                'Merge pace meters set internal marks, though production rollback figures triple '
                'across clusters.'],
  'generic_stall': 'Production rollback rates and runtime faults are escalating even though '
                   'engineering delivery velocity dashboards look exceptional.',
  'remedies': {'stabilize': 'Lift the thirty-day post-merge defect-escape audit higher, run random '
                            'peer concurrency and schema inspections on shipped diffs, and drop '
                            'the raw approval-speed ranking.',
               'backfire': 'Trim pull-request approval targets to fifteen minutes across each '
                           'squad with automated executive escalations and leaderboard rankings on '
                           'turnaround speed across regional service nodes.',
               'mismatch': 'Tighten the fixed weekly deployment quotas per squad, hold bounded '
                           'staging reservations, and push metered integration-environment billing '
                           'across competing software teams across active production.'}},
 {'archetype': 'A4_Proxy_Metric_Gaming',
  'subsystem': 'Search Engine Click-Through Ranker',
  'sentences': ['Marketplace ML devs train neural ranking models audited continually via '
                'headline-fold CTR figures across storefront queries.',
                'Expansion benchmarks link ML group bonuses exclusively to lifting headline-fold '
                'CTR figures three percentage points.',
                'Model weights promote misleading accessory listings priced artificially low; '
                'buyers tap rapidly and bounce inside 3 s, raising CTRs but depressing verified '
                'item orders across categories.',
                'CTR dashboards climb to historic highs, though semiannual order volume and repeat '
                'buyers drop.'],
  'generic_stall': 'Marketplace revenue and buyer retention are falling steadily despite sustained '
                   'gains in search-click engagement dashboards.',
  'remedies': {'stabilize': 'Judge search rankers on thirty-day verified purchases, item return '
                            'rates, and human relevance audits beyond raw CTR ratios across '
                            'regional service nodes.',
               'backfire': 'Retain doubled click-through loss weights per online model update '
                           'using aggressive pruning of candidate rankers missing immediate CTR '
                           'lifts across queries.',
               'mismatch': 'Tighten the per-seller sponsored listing quotas, push merchant catalog '
                           'index write caps to ingestion, and hold partitioned search bandwidth '
                           'across marketplace tiers.'}},
 {'archetype': 'A5_Commons_Depletion',
  'subsystem': 'Multi-Tenant Ceph NVMe Storage Pool',
  'sentences': ['Twenty microservices send reads and writes against a single bare-metal Ceph NVMe '
                'array rated at 180,000 random IOPS across six hosts.',
                'Absent per-app I/O accounting, three analytics teams schedule overlapping '
                'full-table parquet compactions straight through business peak.',
                'Analytics workers push maximal volume to Ceph OSD queues, monopolizing 95% of '
                'aggregate IOPS and starving transactional payment ledgers on those drives.',
                'Checkout commits stall behind multi-second storage queues for apps tied to that '
                'Ceph array.'],
  'generic_stall': 'Storage telemetry shows elevated write latency across transactional '
                   'microservices sharing the primary Ceph NVMe cluster.',
  'remedies': {'stabilize': 'Deploy Ceph dmClock IOPS quotas per app, push hard compaction burst '
                            'ceilings to analytics jobs, and enforce peak-queue billing across '
                            'storage classes.',
               'backfire': 'Install two additional NVMe drives inside a common Ceph pool with '
                           'enlarged global OSD queues and open burst writes across each workload '
                           'during high-volume.',
               'mismatch': 'Enable daily SSD wear and free-block headroom alerts while pushing the '
                           'chronic log-retention bug fix to the storage pipeline under live '
                           'service routing.'}},
 {'archetype': 'A5_Commons_Depletion',
  'subsystem': 'VPC NAT Gateway Ephemeral Ports',
  'sentences': ['Forty containerized workloads send external partner HTTP traffic through a single '
                'cloud NAT gateway holding 55,000 ephemeral SNAT ports.',
                'A price-scraping crawler scales up to 200 pods, opening short-lived TCP sockets '
                'toward hundreds of vendor domains.',
                'Running minus namespace egress caps, crawler TIME-WAIT entries exhaust almost the '
                'entire SNAT port table, preventing payment webhooks and OAuth refreshes from '
                'acquiring outbound sockets.',
                'External API integrations fail for bystander product squads each afternoon under '
                'crawl bursts.'],
  'generic_stall': 'Outbound partner integrations across multiple product squads are failing '
                   'intermittently with socket allocation errors.',
  'remedies': {'stabilize': 'Split NAT egress gateways by workload tier, tighten namespace '
                            'outbound socket quotas, and enforce metered external connection '
                            'accounting per squad during high-volume operational intervals.',
               'backfire': 'Install a second elastic IP address onto a common NAT gateway using '
                           'longer global idle timers and open ephemeral port allocation per pod '
                           'cleanly.',
               'mismatch': 'Enable daily alerts on the hidden SNAT port-table reserve while '
                           'pushing the leaked half-open socket bug fix straight into production '
                           'application pods.'}},
 {'archetype': 'A5_Commons_Depletion',
  'subsystem': 'Shared Redis Session Memory Cluster',
  'sentences': ['Fourteen product apps store login tokens, rate counters, and feature flags inside '
                'a single 256 GB Redis memory fleet.',
                'Recommendation squads begin caching bulky serialized ML embeddings with '
                'thirty-day expiries since RAM carries absent internal billing.',
                'Unbounded embedding expansion packs RAM and triggers global LRU eviction, purging '
                'active user login tokens owned by core checkout and account APIs.',
                'Thousands of authenticated shoppers lose active sessions suddenly across the '
                'retail storefront.'],
  'generic_stall': 'Users across the platform report sudden session drops and rising cache-miss '
                   'rates on the shared Redis memory cluster.',
  'remedies': {'stabilize': 'Introduce isolated Redis keyspace namespaces with hard RAM ceilings '
                            'per squad and push internal chargeback bills to bulky non-session '
                            'embedding footprints.',
               'backfire': 'Install sixty-four gigabytes of RAM inside a common Redis fleet with '
                           'enlarged global object limits and open keyspace writes across each '
                           'team.',
               'mismatch': 'Enable daily alerts on the hidden Redis allocator fragmentation '
                           'reserve while fixing the orphaned key leak draining usable cluster RAM '
                           'across active.'}},
 {'archetype': 'A5_Commons_Depletion',
  'subsystem': 'CI Runner Shared Build Fleet',
  'sentences': ['Sixty software repositories submit continuous integration jobs to a single '
                '120-host build fleet bounded by fixed monthly cloud budgets.',
                'Running minus repository concurrency caps, ML squads launch sixty-job '
                'hyperparameter training matrices even on tiny documentation commits.',
                'Simultaneous training matrices monopolize available build handles for hours, '
                'stranding urgent security patches and payment releases behind massive global '
                'queues.',
                'Critical production hotfixes miss scheduled deployment windows across core '
                'services whenever heavy ML suites execute.'],
  'generic_stall': 'Engineering teams report severe build queue delays disrupting routine '
                   'deployments across the shared CI runner fleet.',
  'remedies': {'stabilize': 'Tighten concurrent runner quotas per repository, hold guaranteed '
                            'release-pipeline build lanes, and push heavy matrix compute charges '
                            'to sponsoring budgets across regional.',
               'backfire': 'Install twenty additional hosts inside a common global runner pool '
                           'using extended queue timers and unlimited concurrent job submissions '
                           'per repository.',
               'mismatch': 'Enable daily alerts on the hidden runner disk-cache headroom while '
                           'pruning the orphaned Docker-layer leak silently filling build volumes '
                           'across hosts.'}},
 {'archetype': 'A5_Commons_Depletion',
  'subsystem': 'CoreDNS Cluster Resolver Pool',
  'sentences': ['Dozens of Kubernetes namespaces resolve internal and external hostnames through a '
                'single eight-replica CoreDNS deployment.',
                'A newly shipped observability sidecar disables local DNS caching and looks up '
                'remote collector domains on each log flush.',
                'Emitting 90,000 raw lookups/s, that sidecar saturates CoreDNS UDP sockets and CPU '
                'cores inside the common resolver fleet, timing out lookups for core payment and '
                'auth pods.',
                'Bystander customer-facing apps suffer widespread hostname resolution timeouts '
                'across Kubernetes.'],
  'generic_stall': 'Microservices across multiple namespaces experience sporadic DNS resolution '
                   'timeouts originating from the shared CoreDNS deployment.',
  'remedies': {'stabilize': 'Provision node-local DNS caches to the hosts, tighten the query-rate '
                            'ceilings per pod, and move the noisy telemetry sidecars to isolated '
                            'resolver pools.',
               'backfire': 'Install four additional CoreDNS pods inside a common resolver pool '
                           'with enlarged UDP socket queues and open lookup bursts across each '
                           'namespace during high-volume.',
               'mismatch': 'Enable daily alerts on the hidden kernel conntrack table headroom '
                           'while fixing the stale UDP session leak draining available lookup '
                           'handles under live service.'}},
 {'archetype': 'A5_Commons_Depletion',
  'subsystem': 'Shared Kafka Broker Network NICs',
  'sentences': ['Eight product domains stream events into twelve colocated Kafka brokers wired '
                'over 25 Gbps network interfaces.',
                'A vehicle-camera analytics squad begins publishing raw uncompressed diagnostic '
                'frames into that broker fleet devoid of bandwidth ceilings.',
                'Massive raw payloads saturate broker ingress and replication NICs across racks, '
                'inflating produce latencies for tiny fraud-alert and ledger streams sharing those '
                'brokers.',
                'Real-time fraud alerts lag behind card swipes throughout the entire payments '
                'platform.'],
  'generic_stall': 'Real-time Kafka event pipelines exhibit climbing producer latencies and '
                   'delayed downstream fraud alerts across the shared broker fleet.',
  'remedies': {'stabilize': 'Tighten broker byte-rate quotas per client, require payload '
                            'compression on media topics, and isolate payment broker groups during '
                            'high-volume operational intervals during high-volume.',
               'backfire': 'Install 40 Gbps top-of-rack ports on a common broker fleet using '
                           'widened socket transmit windows and open producer ingress per topic.',
               'mismatch': 'Enable daily alerts on the hidden broker disk-retention headroom while '
                           'repairing the uncompacted topic leak steadily filling primary NVMe '
                           'partitions.'}},
 {'archetype': 'A5_Commons_Depletion',
  'subsystem': 'PostgreSQL Shared Connection Slots',
  'sentences': ['Twelve internal apps connect directly to one primary PostgreSQL server configured '
                'at 500 shared client handles across production namespaces.',
                'Database roles carry absent per-role ceilings, permitting an ad-hoc campaign '
                'export daemon to spawn 420 parallel sessions during promo launches.',
                'Export sessions monopolize nearly all shared handles simultaneously, leaving '
                'login auth and payment APIs hitting instant FATAL too-many-clients rejections.',
                'Shopper logins and payments fail across the storefront whenever heavy promo '
                'export daemons execute.'],
  'generic_stall': 'Core application services suffer abrupt PostgreSQL connection rejections '
                   'during peak daytime workloads on the shared primary server.',
  'remedies': {'stabilize': 'Tighten hard PostgreSQL handle ceilings per role, push campaign '
                            'export workers to read replicas, and hold separate PgBouncer pools '
                            'for core APIs.',
               'backfire': 'Deploy 800 global max-connections inside a common primary PostgreSQL '
                           'server with relaxed idle pruning and open client handles across each '
                           'application role across regional.',
               'mismatch': 'Enable daily alerts on the hidden transaction-ID age reserve while '
                           'fixing the stalled freeze vacuum job slowly shrinking wraparound '
                           'safety margin across active.'}},
 {'archetype': 'A5_Commons_Depletion',
  'subsystem': 'Host L3 Cache Noisy-Neighbor Slice',
  'sentences': ['Latency-sensitive matching engines execute alongside batch compression pods atop '
                'bare-metal Xeon hosts sharing one physical L3 CPU cache.',
                'Absent hardware cache-way isolation, compression threads stream gigabytes of '
                'blocks over memory buses nonstop.',
                'Streaming compression evicts hot order-book structures owned by colocated '
                'matching engines out of L3 cache lines, forcing costly main-DRAM fetches on trade '
                'lookups.',
                'Tail execution latency jumps sixfold for colocated low-latency trading pods on '
                'those hosts.'],
  'generic_stall': 'Low-latency matching services on shared bare-metal nodes show unexplained DRAM '
                   'stall spikes and degraded execution speeds.',
  'remedies': {'stabilize': 'Tighten Intel Cache Allocation way-masks per workload class, cap '
                            'batch RAM bandwidth, and pin trading pods to dedicated sockets across '
                            'regional service.',
               'backfire': 'Install Xeon processors offering twenty percent larger common L3 '
                           'silicon while maintaining co-scheduled open compression pods beside '
                           'matching engines on hosts.',
               'mismatch': 'Enable daily alerts on the hidden slab-allocator fragmentation '
                           'headroom while patching the background memory leak slowly shrinking '
                           'available Linux host memory pages.'}},
 {'archetype': 'A6_Buffer_Cliff_Collapse',
  'subsystem': 'PostgreSQL Transaction ID Wraparound',
  'sentences': ['High-write ledger PostgreSQL primaries commit 15,000 rows/s at 4 ms query latency '
                'reporting nominal operational panels.',
                'An abandoned reporting snapshot blocked autovacuum freezing on one archived '
                'partition, permitting maximum transaction ID age to climb past 1.9 billion.',
                'Spanning four quarters, two billion available transaction IDs erode incrementally '
                'even though customer read and write timings stay strictly nominal.',
                'Tuesday morning, XID age breaches the hard two-billion ceiling and PostgreSQL '
                'halts all primary database writes immediately.'],
  'generic_stall': 'Database operations encounter a sudden complete write outage across the '
                   'primary ledger cluster after weeks of steady metrics.',
  'remedies': {'stabilize': 'Adopt daily paging alerts whenever the transaction-ID age passes 30% '
                            'of ceiling, kill the stalling idle snapshot, and keep the freeze '
                            'vacuuming active.',
               'backfire': 'Maintain green query-latency monitors across each cluster with '
                           'elevated autovacuum warning thresholds and trimmed background XID '
                           'notices during peak retail periods during high-volume operational.',
               'mismatch': 'Tighten the canonical table lock ordering across ledger workers and '
                           'shorten conflicting row holds via deterministic transaction rollback '
                           'during high-volume operational intervals under live.'}},
 {'archetype': 'A6_Buffer_Cliff_Collapse',
  'subsystem': 'Etcd MVCC Revision Quota Store',
  'sentences': ['Production Kubernetes control planes reconcile thousands of ConfigMap updates at '
                '10 ms etcd write latency.',
                'An unnoticed flag typo turns off scheduled etcd auto-compaction, leaving '
                'historical key revisions piling up within the 8 GB storage cap.',
                'Through eleven sprints, API speed and pod placement stay healthy even as spare '
                'backend storage margin shrinks from 7 GB down to empty.',
                'Hitting the 8 GB mark triggers NOSPACE alarms and flips the entire Kubernetes '
                'control plane read-only overnight.'],
  'generic_stall': 'Control-plane engineers face an abrupt read-only freeze across the Kubernetes '
                   'API server following months of smooth operation.',
  'remedies': {'stabilize': 'Introduce direct alerts when etcd backend-size-to-quota passes 60%, '
                            're-enable revision compaction, and trim high-churn ConfigMap writes '
                            'during high-volume operational intervals during high-volume.',
               'backfire': 'Maintain fast kube-apiserver latency panels per cluster using deferred '
                           'compaction maintenance windows and trimmed auxiliary etcd '
                           'database-size alerts across nodes.',
               'mismatch': 'Tighten deterministic key-lock ordering across Kubernetes admission '
                           'controllers and shorten mutually blocked control waits via bounded '
                           'lease preemption timers.'}},
 {'archetype': 'A6_Buffer_Cliff_Collapse',
  'subsystem': 'Kafka Disk Retention Volume Headroom',
  'sentences': ['Kafka brokers ingest clickstream entries at 600 MB/s reporting sub-millisecond '
                'producer acks and nominal network traffic.',
                'A retention-policy typo sets log lifetime to unlimited on one busy partition, '
                'causing written bytes to outpace deleted bytes each shift.',
                'Spare NVMe space absorbs forty-two shifts of steady log buildup at strictly '
                'nominal producer and consumer latency.',
                'At 03:14 UTC, broker disks hit empty free blocks and crash every partition on the '
                'rack together.'],
  'generic_stall': 'Streaming operations experience an abrupt multi-broker crash halting '
                   'clickstream ingestion after weeks of calm latency graphs.',
  'remedies': {'stabilize': 'Institute daily alerts on the partition retention-growth speed and '
                            'spare disk margin below 30%, restoring the tight time-and-size log '
                            'deletion rules.',
               'backfire': 'Maintain sub-millisecond producer ack charts across each broker with '
                           'ninety-eight percent volume warning thresholds and minimal routine '
                           'retention audits across regional service.',
               'mismatch': 'Tighten the canonical partition-lock ordering during leader elections '
                           'and shorten stalled coordinator holds via bounded lease TTL preemption '
                           'across regional service nodes.'}},
 {'archetype': 'A6_Buffer_Cliff_Collapse',
  'subsystem': 'Linux Inode Table Exhaustion',
  'sentences': ['Front-end Nginx edge servers deliver static assets briskly; gigabyte disk '
                'monitors panel a comfortable 28% occupancy.',
                'A misconfigured PHP session daemon stops unlinking tiny 120-byte files under '
                '`/var/tmp`, consuming 40,000 ext4 inodes each billing cycle.',
                'Since tiny files barely nudge byte-usage telemetry, four million filesystem '
                'inodes evaporate via four months reporting nominal latency.',
                'Depleting free inodes breaks log rotation, temporary uploads, and TLS renewals '
                'instantaneously over all web servers.'],
  'generic_stall': 'Front-end web servers suddenly stop writing logs and fail request uploads '
                   'despite abundant free gigabytes on storage dashboards.',
  'remedies': {'stabilize': 'Apply daily alerts when free filesystem inode ratios dip below 25%, '
                            'enabling scheduled cleanup crons to halt ongoing depletion across '
                            'regional.',
               'backfire': 'Maintain low gigabyte disk-usage percentages per host using trimmed '
                           'filesystem exporter cadence and muted secondary inode-count warnings '
                           'across web fleets.',
               'mismatch': 'Tighten the canonical lock ordering across web worker filesystem '
                           'descriptors and shorten contending local file waits via bounded '
                           'timeout preemption timers.'}},
 {'archetype': 'A6_Buffer_Cliff_Collapse',
  'subsystem': 'TLS Certificate Expiry Trust Store',
  'sentences': ['Internal microservice mTLS links clear 80,000 RPCs/s reporting error-free '
                'handshake telemetry on production panels.',
                'A firewall rule change ninety rotations earlier blocked the automated '
                'certificate-renewal daemon from reaching the signing CA.',
                'Active leaf certificates keep validating packets normally via three months even '
                'as leftover validity shrinks toward expiry unnoticed.',
                'At midnight UTC, certificates expire together and cluster-wide internal RPC '
                'traffic drops to no in a single stroke.'],
  'generic_stall': 'Internal microservice communication fails completely across every cluster '
                   'following months of spotless TLS handshake metrics.',
  'remedies': {'stabilize': 'Enable daily alerts on the certificate expiry margin twenty-one days '
                            'ahead, reopening the blocked firewall path straight to the internal '
                            'signing CA.',
               'backfire': 'Maintain error-free mTLS handshake panels across each cluster with '
                           'wider alert grace periods and muted low-priority renewal daemon '
                           'notices during high-volume operational intervals.',
               'mismatch': 'Tighten the canonical TLS handshake initiation order across service '
                           'meshes and shorten mutually blocked authentication leases via bounded '
                           'timeouts under live service routing.'}},
 {'archetype': 'A6_Buffer_Cliff_Collapse',
  'subsystem': 'PostgreSQL Replication Slot WAL Disk',
  'sentences': ['Primary retail PostgreSQL hosts execute checkout orders at 6 ms response latency '
                'reporting nominal CPU traffic.',
                'An abandoned analytics replica leaves its logical replication slot active, '
                'forcing the primary host to retain generated WAL segments on disk.',
                'Three terabytes of dedicated WAL storage retain ten billing cycles of retained '
                'transaction logs without slowing any customer checkout query.',
                'Once the final gigabyte fills, PostgreSQL panics immediately and aborts active '
                'storefront write transactions.'],
  'generic_stall': 'E-commerce order writes halt instantly on the primary PostgreSQL server after '
                   'days of completely nominal query performance.',
  'remedies': {'stabilize': 'Mandate alerts on replication-slot retained WAL gigabytes, tighten '
                            '`max_slot_wal_keep_size` ceilings, and drop abandoned analytics slots '
                            'during high-volume.',
               'backfire': 'Maintain calm checkout query-latency charts per database using relaxed '
                           'storage polling cadence and trimmed warnings tied to inactive '
                           'analytics slots.',
               'mismatch': 'Tighten the canonical row-lock ordering across retail PostgreSQL '
                           'tables and shorten cyclically contending database updates via bounded '
                           'lock preemption timeouts.'}},
 {'archetype': 'A6_Buffer_Cliff_Collapse',
  'subsystem': 'Netty Direct Off-Heap Memory Pool',
  'sentences': ['Reactive Java Netty gateway pods keep level 42% JVM heap usage and nominal API '
                'latency via nineteen shifts.',
                'An exception branch forgets to release pooled off-heap byte slices, leaking 600 '
                'KB of native pod RAM each tick.',
                'Standard JVM heap panels stay level while spare native pod memory margin shrinks '
                'incrementally toward the 8 GB cgroup ceiling.',
                'Crossing 8 GB native RSS invokes the Linux kernel OOM killer, sending SIGKILL to '
                'gateway pods immediately.'],
  'generic_stall': 'API gateway pods restart instantly without warning even though JVM heap and '
                   'latency metrics appear flat beforehand.',
  'remedies': {'stabilize': 'Provision daily alerts on the Netty direct-memory reserve and native '
                            'pod RSS, patching the missing `ReferenceCountUtil.release` call '
                            'leaking pooled byte slices.',
               'backfire': 'Maintain level JVM heap utilization graphs across each gateway with '
                           'longer restart windows and trimmed native RSS drift notices across '
                           'regional service nodes.',
               'mismatch': 'Tighten the canonical channel lock ordering across Netty event-loop '
                           'handlers and shorten contending asynchronous stream waits via '
                           'deterministic rollback across active production clusters.'}},
 {'archetype': 'A6_Buffer_Cliff_Collapse',
  'subsystem': 'RabbitMQ Unacked Queue RAM Headroom',
  'sentences': ['Order-fulfillment RabbitMQ brokers accept 12,000 events/s reporting '
                'sub-millisecond publish latency and nominal producer status over every production '
                'messaging queue.',
                'A slowed warehouse consumer acknowledges events 2% below arrival pace, '
                'accumulating unacknowledged payloads in broker RAM.',
                'Ample RAM retains thirty-six shifts of steady buildup while upstream publish '
                'monitors stay level and healthy.',
                'Crossing the 40% memory watermark causes RabbitMQ to freeze all upstream producer '
                'sockets immediately.'],
  'generic_stall': 'Upstream fulfillment services instantly block on broker publishes after more '
                   'than a day of flawless messaging metrics.',
  'remedies': {'stabilize': 'Establish daily alerts on unacknowledged queue depth and broker '
                            'memory-watermark margin, scaling and repairing lagging warehouse '
                            'consumer pods across regional service nodes.',
               'backfire': 'Maintain flat sub-millisecond publish latency charts per broker using '
                           'raised memory watermark thresholds and muted warehouse backlog '
                           'warnings cleanly.',
               'mismatch': 'Tighten the canonical queue-lock ordering across RabbitMQ shovel '
                           'workers and shorten mutually blocked consumer leases via bounded '
                           'preemption TTLs.'}},
 {'archetype': 'A7_Circular_Deadlock',
  'subsystem': 'Postgres Dual-Table Row Lock Order',
  'sentences': ['Order-pay and settlement workers patch `accounts` and `ledger_entries` PostgreSQL '
                'tables effortlessly under quiet traffic.',
                'A settlement batch patch begins modifying tables in reverse sequence, pinning '
                '`ledger_entries` rows first and polling `accounts` second.',
                'Order-pay sessions retain exclusive `accounts` row pins and poll '
                '`ledger_entries`, trapping settlement and order-pay workers in a reciprocal grip '
                'where all SQL sessions hang indefinitely.',
                'Active database connections sit frozen near 1% CPU as order commits hang solid '
                'across all tiers.'],
  'generic_stall': 'PostgreSQL commit throughput has stalled near no across checkout and '
                   'settlement workers despite low CPU utilization.',
  'remedies': {'stabilize': 'Mandate canonical table-and-key acquisition sequence across the '
                            'workers, cut the reverse ordering, and push automatic deterministic '
                            'rollback to conflicting row holds.',
               'backfire': 'Deploy ten-minute lock persistence per SQL session with enlarged '
                           'checkout thread pools retaining connections ahead of conflicting row '
                           'releases during high-volume operational.',
               'mismatch': 'Tighten the cross-zone replica failover query ceilings and drop the '
                           'nonessential reporting reads gracefully during primary PostgreSQL node '
                           'outages under live service.'}},
 {'archetype': 'A7_Circular_Deadlock',
  'subsystem': 'Microservice Synchronous RPC Mesh',
  'sentences': ['Order, Inventory, and Pricing services run fixed fifty-thread synchronous HTTP '
                'pools displaying crisp response latency.',
                'A loyalty patch makes Pricing query Order for historical tier attributes inside '
                'calls originally dispatched by Inventory.',
                'Under busy checkout volume, Order fills its fifty threads polling Inventory, '
                'Inventory fills its pool polling Pricing, and Pricing hangs needing a free thread '
                'handle on Order.',
                'Worker pools across all three tiers hang frozen, completing nil checkouts until '
                'manual restarts.'],
  'generic_stall': 'Order, Inventory, and Pricing services have stopped completing requests '
                   'simultaneously despite minimal CPU and memory traffic.',
  'remedies': {'stabilize': 'Open acyclic service layering, pass customer tier fields inline, and '
                            'shorten per-hop lease preemption timers to clear frozen RPC rings '
                            'during high-volume.',
               'backfire': 'Approve 180-second synchronous HTTP client timeouts per tier using '
                           'enlarged worker pools retaining queued calls ahead of busy peer '
                           'replies.',
               'mismatch': 'Tighten intake ceilings around degraded pricing zones and drop '
                           'optional recommendation lookups gracefully instead of shifting full '
                           'failover traffic to peers.'}},
 {'archetype': 'A7_Circular_Deadlock',
  'subsystem': 'Kubernetes InitContainer Startup Dependency',
  'sentences': ['Identity and Settings pods roll out reliably under routine updates since live '
                'replicas answer boot lookups.',
                'Following full data-center power restoration, Identity and Settings workloads '
                'boot cold devoid of live replicas.',
                'Identity init containers probe Settings readiness endpoints prior to binding '
                'ports; Settings init containers probe Identity JWKS key endpoints prior to '
                'reporting ready.',
                'All Kubernetes workloads sit trapped indefinitely inside Init state, stranding '
                'core cluster APIs completely dark.'],
  'generic_stall': 'Core Auth and Config deployments remain stuck in startup across the cluster '
                   'following full power restoration.',
  'remedies': {'stabilize': 'Establish acyclic boot hierarchy, bundle the cached bootstrap keys '
                            'inside Config, and drop the cyclic startup readiness probes off '
                            'dependent deployments.',
               'backfire': 'Keep one-hour init-container probe persistence across each pod with '
                           'additional startup replicas polling patiently ahead of companion '
                           'endpoint readiness across regional service.',
               'mismatch': 'Tighten the per-zone pod failover limits and drop the optional API '
                           'routes gracefully so zone recovery cannot swamp remaining hosts across '
                           'active.'}},
 {'archetype': 'A7_Circular_Deadlock',
  'subsystem': 'Distributed ZooKeeper Dual-Lock Lease',
  'sentences': ['Two distributed ETL coordinators acquire ephemeral ZooKeeper leases on storage '
                'shards prior to multi-shard account merges across production lakehouses.',
                'A refactor splits merge jobs across Shard-1 and Shard-2 using mismatched lease '
                'acquisition order between all coordinator processes.',
                'Coordinator-1 pins the Shard-1 lease as seeking Shard-2; Coordinator-2 pins the '
                'Shard-2 lease as seeking Shard-1, suspending lakehouse merges indefinitely.',
                'Multi-shard ETL updates hang solid as frozen coordinators cling to unexpired '
                'ZooKeeper ephemeral leases.'],
  'generic_stall': 'Cross-shard ETL merge pipelines have ground to a complete standstill with '
                   'frozen coordinators holding active ZooKeeper sessions.',
  'remedies': {'stabilize': 'Tighten ascending lexicographical lease ordering across coordinators '
                            'and shorten ZooKeeper preemption TTLs so stalled shard leases roll '
                            'back across regional service nodes.',
               'backfire': 'Retain thirty-minute ZooKeeper ephemeral session windows per '
                           'coordinator using separate standby workers queued behind active shard '
                           'leases across active production clusters.',
               'mismatch': 'Tighten the per-shard traffic isolation ceilings and drop the '
                           'low-priority ETL mirror streams gracefully instead of shifting failed '
                           'shard jobs to peers.'}},
 {'archetype': 'A7_Circular_Deadlock',
  'subsystem': 'Go Worker Synchronous Channel Ring',
  'sentences': ['A high-speed Go log parser connects ingestion and enrichment goroutines via '
                'bounded channels moving 50,000 lines/s.',
                'Engineers add a synchronous warning channel sending parse errors out of '
                'enrichment goroutines straight back into ingestion goroutines.',
                'Under a burst of malformed lines, ingestion fills the forward channel and hangs '
                'on send; enrichment fills the return channel and hangs sending warnings back '
                'toward ingestion.',
                'Goroutine pools freeze solid, advancing nil lines as outbound network sockets sit '
                'empty.'],
  'generic_stall': 'The Go log-parsing pipeline has stopped advancing records altogether while CPU '
                   'usage sits near no.',
  'remedies': {'stabilize': 'Deploy acyclic one-way channel topology, push parse warnings to '
                            'non-blocking `select` rollbacks, and keep the strict canonical '
                            'acquisition order active across goroutines.',
               'backfire': 'Run infinite channel send persistence across each goroutine with '
                           'additional ingestion workers waiting patiently ahead of downstream '
                           'enrichment channel drains during high-volume operational.',
               'mismatch': 'Tighten per-worker failover traffic ceilings and drop debug log tiers '
                           'gracefully instead of shifting full parsing bursts to peer hosts under '
                           'live service.'}},
 {'archetype': 'A7_Circular_Deadlock',
  'subsystem': 'Helm Chart CRD Webhook Bootstrap',
  'sentences': ['Cluster TLS automation runs Cert-Operator pods plus an admission webhook '
                'validating custom Issuer YAML specs under steady traffic.',
                'A major upgrade recreates the Cert-Operator namespace and registers its '
                'validating webhook prior to pod boot.',
                'Booting the Cert-Operator PLC depends on mounting a TLS secret issued by its '
                'Issuer object, as creating that Issuer expects validation out of the unbooted '
                'Cert-Operator webhook pod.',
                'Cluster certificate provisioning hangs indefinitely, stranding unschedulable pods '
                'and rejected custom YAML specs.'],
  'generic_stall': 'TLS automation upgrades have halted mid-rollout across the cluster with pods '
                   'unable to initialize.',
  'remedies': {'stabilize': 'Tighten canonical bootstrap phases using self-signed secrets and add '
                            'a webhook exemption on the Cert-Operator namespace during boot during '
                            'high-volume operational intervals.',
               'backfire': 'Operate forty-five-minute Helm upgrade hooks per release using '
                           'persistent webhook reconciliation polling ahead of controller pod '
                           'readiness across clusters.',
               'mismatch': 'Tighten the request ceilings around failing certificate zones and '
                           'serve the cached trust bundles instead of shifting full signing volume '
                           'to peers.'}},
 {'archetype': 'A7_Circular_Deadlock',
  'subsystem': 'Linux VFS Mount-Namespace Lock Cycle',
  'sentences': ['Kubernetes worker hosts run userspace FUSE object-storage mounts alongside '
                'routine OCI sandbox launches across production clusters.',
                'A storage driver patch inserts a path-probe inside the FUSE daemon invoking '
                '`stat` within the OCI mount tree.',
                'Sandbox startup retains the kernel mount-namespace mutex during FUSE '
                'initialization; the FUSE daemon enters `stat` seeking that exact mount-namespace '
                'mutex.',
                'OCI sandbox launches hang indefinitely in uninterruptible kernel D-state sleep on '
                'affected Kubernetes worker hosts.'],
  'generic_stall': 'Kubernetes worker nodes exhibit frozen container startups stuck in '
                   'uninterruptible kernel pause states.',
  'remedies': {'stabilize': 'Break the cyclic VFS reentry reliably by resolving FUSE paths outside '
                            'the mount namespace and shorten the kernel-to-userspace mount '
                            'preemption timeout.',
               'backfire': 'Apply twenty-minute container runtime launch deadlines across each '
                           'host with additional kubelet threads retaining mount calls ahead of '
                           'completion across regional service.',
               'mismatch': 'Tighten the pod-eviction ceilings around degraded storage hosts and '
                           'drop the batch workloads gracefully instead of overloading healthy '
                           'cluster peers across active.'}},
 {'archetype': 'A7_Circular_Deadlock',
  'subsystem': 'Spark Broadcast Join Shuffle Barrier',
  'sentences': ['Analytic Spark jobs join multi-terabyte parquet fact tables across thirty cluster '
                'executors across predictable map-reduce shuffle stages.',
                'A SQL planner rewrite pairs two reciprocal broadcast-exchange stages sharing one '
                'bounded executor heap partition across YARN workers.',
                'Executor Pool-1 pins heap pages polling shuffle pins owned by Pool-2; Pool-2 pins '
                'pages polling broadcast fragments owned by Pool-1, halting disk spill progress.',
                'Analytical DAG stages hang silently, finishing nil Spark tasks until platform '
                'operators cancel the batch job.'],
  'generic_stall': 'Analytical Spark jobs are hanging indefinitely midway through join stages with '
                   'no task progress across executors.',
  'remedies': {'stabilize': 'Tighten canonical DAG ordering on broadcast exchanges, isolate '
                            'spillable shuffle partitions, and shorten preemption timers on '
                            'stalled leases across regional service nodes.',
               'backfire': 'Use thirty-minute Spark network fetch persistence per stage using '
                           'enlarged task-runner pools retaining pinned shuffle partitions ahead '
                           'of remote fragments.',
               'mismatch': 'Tighten failover partition reassignment ceilings per executor and drop '
                           'optional speculative outputs gracefully instead of overloading '
                           'remaining Spark hosts.'}},
 {'archetype': 'A8_Cascading_Spillover',
  'subsystem': 'Multi-AZ Stateless API Fleet',
  'sentences': ['Three cloud availability zones split 90,000 API calls per sec evenly, keeping '
                'cluster traffic near 68% among stateless fleets.',
                'A breaker fault disconnects AZ-1, leading global DNS routing to push 30,000 extra '
                'RPS to AZ-2 and AZ-3.',
                'AZ-2 breaches RAM headroom and drops out of rotation; global routing instantly '
                'hands 90,000 RPS to lone AZ-3, crashing it too.',
                'Inside 120 sec, every availability zone crashes one following another, darkening '
                'the entire cloud zone.'],
  'generic_stall': 'Regional API availability has collapsed across all three availability zones '
                   'following a localized single-zone disruption.',
  'remedies': {'stabilize': 'Apply per-zone ingress ceiling at 85% load and drop the nonessential '
                            'background requests rather than pushing the failed-zone flood into '
                            'remaining clusters.',
               'backfire': 'Leave automatic global DNS rerouting across each zone with open '
                           'ingress admission across active clusters so failed traffic redirects '
                           'immediately during high-volume operational.',
               'mismatch': 'Lift the exponential retry backoff delay higher, widen the randomized '
                           'jitter spacing, and tighten the client attempt ceiling against resend '
                           'storms under live.'}},
 {'archetype': 'A8_Cascading_Spillover',
  'subsystem': 'Consistent-Hash Memcached Ring',
  'sentences': ['An eight-host Memcached ring retains hot catalog keys near 74% NIC traffic on '
                'each bare-metal host.',
                'A kernel panic knocks Cache-3 offline, leading client libraries to remap keys '
                'owned by Cache-3 clockwise to Cache-4.',
                'Doubled query volume saturates the Cache-4 NIC and evicts Cache-4, handing '
                'combined keys from Cache-3 and Cache-4 to Cache-5.',
                'Ring hosts drop out clockwise one by one, dumping the entire cache miss stream to '
                'primary storage.'],
  'generic_stall': 'The Memcached cluster has suffered rapid multi-node evictions driving severe '
                   'traffic to the backing database.',
  'remedies': {'stabilize': 'Spread virtual hash buckets evenly, tighten per-shard RPS caps, and '
                            'return controlled cache-bypass misses to shield peer hosts during '
                            'high-volume operational intervals.',
               'backfire': 'Maintain immediate clockwise keyspace remapping per client onto live '
                           'ring hosts using open per-host request routing ahead of failover.',
               'mismatch': 'Lift the exponential retry spacing higher, widen the randomized jitter '
                           'windows, and tighten the caller attempt limits so timed-out lookups '
                           'stop multiplying RPC traffic.'}},
 {'archetype': 'A8_Cascading_Spillover',
  'subsystem': 'Global Anycast DNS Traffic Failover',
  'sentences': ['Three Anycast DNS edge sites resolve 600,000 queries per sec reliably around 70% '
                'processor traffic on every metro deployment.',
                'Optical trunk cuts isolate Site-BOS, withdrawing BGP routes and forwarding '
                '200,000 extra QPS to Site-IAD immediately.',
                'Site-IAD saturates CPU, loses BGP keepalives, and withdraws routes too, pushing '
                '400,000 QPS to Site-ORD and crashing it as well.',
                'Back-to-back edge site outages blackhole authoritative DNS resolution among the '
                'coastal metropolitan trunk.'],
  'generic_stall': 'Authoritative DNS resolution has failed across multiple eastern regions '
                   'following an isolated transit fiber cut.',
  'remedies': {'stabilize': 'Mandate per-PoP query-rate ceiling alongside graceful low-priority '
                            'response dropping, holding the failing PoP isolated instead of '
                            'pushing excess traffic into peers.',
               'backfire': 'Deploy automatic BGP failover across active PoPs with open local query '
                           'caps routing redirected traffic straight to live sites across regional '
                           'service.',
               'mismatch': 'Lift the keepalive packet priority higher, lengthen the retry backoff '
                           'delay, and activate the BGP route-flap damping penalties against '
                           'withdrawal waves across active.'}},
 {'archetype': 'A8_Cascading_Spillover',
  'subsystem': 'Multi-Region Kafka Mirror Cluster',
  'sentences': ['Kafka broker clusters in IAD, DUB, and SIN operate comfortably near 75% NVMe '
                'write traffic during daytime ingest.',
                'A storage controller fault takes IAD offline, making producer SDKs reroute '
                'US-East event streams to DUB brokers.',
                'Transatlantic volume saturates DUB broker disks and breaks health probes, handing '
                'combined US-East and EU-West streams to SIN.',
                'All triple streaming clusters fail one following another within six intervals, '
                'stopping global event ingestion pipelines.'],
  'generic_stall': 'Worldwide Kafka event ingestion has gone down across three continents '
                   'following a single-region storage failure.',
  'remedies': {'stabilize': 'Tighten per-cluster ingress quotas, hold faulted-region streams '
                            'inside local disk queues, and drop low-priority telemetry topics '
                            'under cross-region failover across regional.',
               'backfire': 'Approve automatic continental producer failover per topic using open '
                           'broker ingress caps routing stranded event streams straight to live '
                           'clusters.',
               'mismatch': 'Lift the jittered exponential producer retry backoff higher and '
                           'tighten the per-batch attempt ceilings to halt self-multiplying broker '
                           'timeout waves across continents.'}},
 {'archetype': 'A8_Cascading_Spillover',
  'subsystem': 'Kubernetes Ingress Controller Node Pool',
  'sentences': ['Six bare-metal ingress hosts terminate 180,000 live WebSocket chat channels '
                'evenly, keeping descriptor traffic near 76% on every host.',
                'A DIMM hardware fault reboots Ingress-1, forwarding 30,000 reconnecting mobile '
                'clients to five sibling ingress hosts.',
                'Ingress-2 breaches kernel file-descriptor caps and crashes, handing greater '
                'shares to Ingress-3 through Ingress-6 and crashing remaining hosts one by one.',
                'Live WebSocket chat drops off every Kubernetes ingress host within 90 sec.'],
  'generic_stall': 'All six Kubernetes ingress hosts crashed sequentially, severing active '
                   'WebSocket chat sessions across the platform.',
  'remedies': {'stabilize': 'Establish per-host active socket ceiling at 85% of descriptor limits '
                            'and drop the idle chat clients gracefully during unexpected ingress '
                            'host failures.',
               'backfire': 'Keep automatic kube-proxy rerouting across each host with open socket '
                           'admission limits transferring dropped WebSocket sessions straight to '
                           'live ingress nodes during high-volume.',
               'mismatch': 'Lift the randomized client reconnect backoff window higher '
                           'exponentially and tighten the retry attempt caps to dampen '
                           'self-multiplying reconnection surges under live service.'}},
 {'archetype': 'A8_Cascading_Spillover',
  'subsystem': 'Sharded Vitess MySQL Keyspace',
  'sentences': ['Four read-only Vitess MySQL tablets answer 40,000 SQL reporting queries per sec '
                'near 78% NVMe traffic during daytime crests.',
                'Tablet-1 drops offline on an unexpected SSD fault, making VTGate route 10,000 '
                'extra QPS to Tablet-2 immediately.',
                'Tablet-2 saturates disk queues, trips its 10 sec lag gate, and leaves rotation, '
                'handing mounting read traffic to Tablet-3 and Tablet-4.',
                'Read tablets leave serving rotation one by one, stalling internal analytics '
                'dashboards company-wide.'],
  'generic_stall': 'All Vitess MySQL read replicas have dropped out of serving rotation following '
                   'a single-replica disk outage.',
  'remedies': {'stabilize': 'Tighten per-tablet VTGate query ceilings at 85% I/O utilization and '
                            'reject heavy ad-hoc reports gracefully during unexpected replica '
                            'outages during high-volume operational.',
               'backfire': 'Retain automatic VTGate read failover per shard using open per-tablet '
                           'query admission keeping all reporting SQL traffic routed straight '
                           'across live tablets.',
               'mismatch': 'Lift the jittered query retry backoff higher with randomized wait '
                           'delays and tight client attempt ceilings so timed-out SQL reads stop '
                           'multiplying load.'}},
 {'archetype': 'A8_Cascading_Spillover',
  'subsystem': 'CDN Edge Origin Failover Group',
  'sentences': ['Three media origin servers fulfill cache-miss HLS video segments reliably near '
                '72% outbound NIC traffic on every broadcast tier.',
                'Origin-1 faults on a RAID array error, making CDN shields forward miss volume to '
                'Origin-2 immediately.',
                'Origin-2 saturates 100 Gbps NICs and returns HTTP 503 codes, making edges route '
                'Origin-1 and Origin-2 fetches to Origin-3.',
                'Video origin servers drop out one following another, blacking out live HLS '
                'broadcast streams worldwide.'],
  'generic_stall': 'Live video playback has failed globally after all three media origin servers '
                   'went unreachable one after another.',
  'remedies': {'stabilize': 'Deploy per-origin miss-rate ceiling at the CDN shield and step the '
                            'viewers down to lower-bitrate manifests instead of pushing failed '
                            'traffic to peers.',
               'backfire': 'Run automatic 503 origin-miss forwarding across each shield with open '
                           'bitrate caps routing every failed video request straight to live '
                           'origin servers across regional.',
               'mismatch': 'Turn on the origin-shield request coalescing, lift the staggered cache '
                           'expiry jitter, and lengthen the retry spacing to dampen concurrent '
                           'fetch storms across active.'}},
 {'archetype': 'A8_Cascading_Spillover',
  'subsystem': 'Distributed Elasticsearch Ingest Tier',
  'sentences': ['Five Elasticsearch ingest nodes parse 250,000 JSON logs per sec reliably near 75% '
                'JVM heap occupancy on every telemetry host.',
                'Malformed oversized traces trigger OutOfMemoryError on Ingest-1, ejecting that '
                'server out of active routing.',
                'Logstash forwarders immediately reroute ingestion pipelines to Ingest-2 through '
                'Ingest-5, driving Ingest-2 past heap caps and handing greater shares to sibling '
                'nodes.',
                'Ingest nodes terminate one following another within 180 sec, stopping aggregated '
                'log storage.'],
  'generic_stall': 'Centralized log collection stopped after all five Elasticsearch ingest nodes '
                   'terminated sequentially within minutes.',
  'remedies': {'stabilize': 'Tighten per-host bulk-ingest rate ceilings and drop low-priority '
                            'debug logs at Logstash rather than shifting failed traffic to peers '
                            'across regional.',
               'backfire': 'Operate automatic Logstash batch forwarding per pipeline using open '
                           'queue routing shifting failed-host traffic straight to live '
                           'Elasticsearch ingest servers.',
               'mismatch': 'Lift the exponential backoff delay on Logstash HTTP retries higher, '
                           'widen the jitter spacing, and tighten the per-batch resend caps '
                           'against ingest storms.'}}]

PARKINSONS_A: list[dict] = [{'subsystem': 'gRPC Checkout Retry Mesh',
  'placebo_polished': 'Publish an executive 99.95% checkout reliability charter, institute '
                      'fifteen-minute color-coded steering briefings, and mandate quarterly P99 '
                      'resilience sign-off scorecards across leadership to strengthen stakeholder '
                      'confidence.',
  'placebo_plain': 'Copy checkout alert timestamps into a shared text log, rename the monitoring '
                   'dashboard tab, and attach standard date headers to archived incident notes '
                   'every Friday.'},
 {'subsystem': 'BGP Route Reflector Cluster',
  'placebo_polished': 'Ratify a four-nines backbone availability pledge, publish weekly '
                      'board-level routing scorecards, and convene daily executive alignment '
                      'reviews featuring traffic-light badges.',
  'placebo_plain': 'Export route-reflector log filenames into a monthly archive folder, tidy '
                   'spreadsheet column widths, and standardize ticket subject lines across network '
                   'operations notes.'},
 {'subsystem': 'CDN Origin Shield Revalidation',
  'placebo_polished': 'Issue a 99.98% storefront uptime commitment, circulate biweekly executive '
                      'cache-performance scorecards, and designate senior reliability sponsors to '
                      'chair morning readiness huddles across regional teams.',
  'placebo_plain': 'Save morning CDN dashboard screenshots into the shared wiki, adjust font '
                   'colors on status pages, and renumber archived catalog incident records in '
                   'chronological order.'},
 {'subsystem': 'Elasticsearch Shard Recovery Storm',
  'placebo_polished': 'Mandate a 99.9% logging SLA charter, present color-coded shard-health '
                      'executive briefings, and ratify monthly governance attestations across '
                      'senior platform directors.',
  'placebo_plain': 'Move old Elasticsearch ticket drafts into an archive subfolder, format weekly '
                   'meeting minutes consistently, and update team contact tables inside the '
                   'operations runbook.'},
 {'subsystem': 'Kafka Consumer Group Rebalance',
  'placebo_polished': 'Institute a 99.95% streaming-throughput governance badge, circulate hourly '
                      'executive RAG scorecards, and mandate leadership visibility sign-offs on '
                      'all weekly consumer lag narratives.',
  'placebo_plain': 'Record consumer lag values in a plain CSV ledger, tidy chart legend labels, '
                   'and file weekly Kafka shift handoff notes alphabetically.'},
 {'subsystem': 'PgBouncer Transaction Worker Pool',
  'placebo_polished': 'Publish an executive four-nines database charter, unveil color-coded P99 '
                      'transaction scorecards, and align cross-functional directors through weekly '
                      'status town halls.',
  'placebo_plain': 'Rename the PgBouncer monitoring folder, copy daily summary timestamps into a '
                   'plain logbook, and clean up paragraph formatting inside historical incident '
                   'tickets.'},
 {'subsystem': 'Kubernetes Scheduler Pod Preemption',
  'placebo_polished': 'Mandate a 99.9% GPU fleet productivity charter, distribute weekly executive '
                      'utilization scorecards, and establish formal leadership review committees '
                      'governing cluster messaging across teams.',
  'placebo_plain': 'Export scheduler event dates into a reference spreadsheet, adjust wiki table '
                   'borders, and standardize filing tags on batch-job outage notes inside the '
                   'folder.'},
 {'subsystem': 'Redis Cluster Slot Migration',
  'placebo_polished': 'Ratify a 99.99% session-continuity pledge, broadcast fifteen-minute '
                      'executive briefing decks, and introduce quarterly reliability certification '
                      'badges across platform leadership.',
  'placebo_plain': 'Archive Redis console printouts into dated directories, unify bullet '
                   'formatting in shift logs, and update team roster names on the internal '
                   'overview page.'},
 {'subsystem': 'Kubernetes HPA Pod Autoscaler',
  'placebo_polished': 'Launch a 99.95% search-responsiveness executive charter, distribute daily '
                      'P99 scorecard summaries, and align senior stakeholders around color-coded '
                      'quarterly elasticity benchmarks across regions.',
  'placebo_plain': 'Save replica-count snapshots as plain CSV rows, reorganize monitoring '
                   'bookmarks by team, and tidy paragraph spacing in autoscaling review notes '
                   'after shifts.'},
 {'subsystem': 'TCP BBR Pacing Rate Controller',
  'placebo_polished': 'Institute a four-nines WAN replication SLA charter, issue executive '
                      'cross-region scorecards, and hold weekly steering-committee reviews with '
                      'color-coded link ratings.',
  'placebo_plain': 'Log daily WAN transfer dates inside a shared notebook, relabel graph axis '
                   'titles clearly, and sort historical replication summaries into yearly archive '
                   'folders.'},
 {'subsystem': 'Datadog Metric Ingestion Shaper',
  'placebo_polished': 'Publish a 99.95% telemetry-freshness mandate, present color-coded board '
                      'briefings, and ratify formal quarterly observability excellence scorecards '
                      'across senior engineering directors every quarter.',
  'placebo_plain': 'Copy ingestion alert headlines into a plain text digest, standardize folder '
                   'dates cleanly, and refresh footer timestamps on internal observability wiki '
                   'pages.'},
 {'subsystem': 'CDN Anycast Traffic Steering Engine',
  'placebo_polished': 'Adopt a 99.99% European streaming charter, circulate executive regional '
                      'scorecards hourly, and sponsor visible leadership alignment calls during '
                      'peak broadcasts.',
  'placebo_plain': 'Export DNS weight tables into an archival spreadsheet, align column text '
                   'formatting, and attach standard region labels to weekly operations status '
                   'notes.'},
 {'subsystem': 'HTTP Healthz Synthetic Probe',
  'placebo_polished': 'Issue a 99.995% executive service-excellence banner, host monthly '
                      'leadership recognition ceremonies, and distribute glossy color-coded '
                      'reliability scorecards to board stakeholders across divisions.',
  'placebo_plain': 'Archive probe report PDFs inside a quarterly directory, adjust slide header '
                   'spacing, and record incident dates in a plain operations shift checklist.'},
 {'subsystem': 'API Median Latency SLA Monitor',
  'placebo_polished': 'Ratify an assertive 20 ms executive API charter, circulate color-coded '
                      'latency scorecards weekly, and mandate director attestations across gateway '
                      'squads.',
  'placebo_plain': 'Save weekly API chart images inside a shared drive, fix heading capitalization '
                   'on the wiki, and list closed ticket numbers sequentially.'},
 {'subsystem': 'CDN Cache Hit Ratio Scorecard',
  'placebo_polished': 'Champion a 99% edge-efficiency executive initiative, publish color-coded '
                      'monthly leaderboard decks, and convene cross-functional leadership summits '
                      'celebrating storefront performance across all retail regions.',
  'placebo_plain': 'Store exported cache-report tables inside an archive folder, tidy spreadsheet '
                   'cell borders, and update document author initials on the storefront operations '
                   'runbook.'},
 {'subsystem': 'Automated Code Review Turnaround KPI',
  'placebo_polished': 'Proclaim an enterprise delivery-excellence charter targeting 99.5% rapid '
                      'approvals, circulate executive velocity scorecards, and host monthly '
                      'leadership visibility showcases.',
  'placebo_plain': 'Copy weekly pull-request totals into a plain text log, sort meeting agendas '
                   'chronologically, and apply uniform date formatting to archived squad notes.'},
 {'subsystem': 'Multi-Tenant Ceph NVMe Storage Pool',
  'placebo_polished': 'Mandate a 99.95% storage-fairness executive charter, circulate weekly P99 '
                      'disk scorecards, and establish cross-department steering briefings with '
                      'color-coded readiness banners for leadership.',
  'placebo_plain': 'Export Ceph cluster status lines into a monthly text archive, rename '
                   'monitoring tabs cleanly, and standardize header lines in storage handoff '
                   'logs.'},
 {'subsystem': 'Shared Redis Session Memory Cluster',
  'placebo_polished': 'Ratify a four-nines session-stability pledge, publish color-coded executive '
                      'memory scorecards, and institute quarterly governance sign-offs across '
                      'product vice presidents.',
  'placebo_plain': 'Save Redis memory summary exports in a dated folder, straighten table margins '
                   'on the wiki, and group closed session incident tickets alphabetically.'},
 {'subsystem': 'CoreDNS Cluster Resolver Pool',
  'placebo_polished': 'Issue a 99.99% cluster-resolution SLA mandate, deliver fifteen-minute '
                      'executive status briefings, and align department heads behind formal '
                      'quarterly DNS excellence scorecards across teams.',
  'placebo_plain': 'Log DNS outage dates in a plain text file, tidy dashboard folder names, and '
                   'refresh team paging roster listings inside the wiki.'},
 {'subsystem': 'PostgreSQL Shared Connection Slots',
  'placebo_polished': 'Publish an authoritative 99.95% database-access charter, unveil color-coded '
                      'executive slot scorecards, and convene weekly director forums on workload '
                      'stewardship.',
  'placebo_plain': 'Copy connection-error timestamps into a shared archive sheet, unify font sizes '
                   'in status documents, and renumber past database incident summaries '
                   'chronologically.'},
 {'subsystem': 'PostgreSQL Transaction ID Wraparound',
  'placebo_polished': 'Enact a 99.99% ledger-continuity executive charter, distribute color-coded '
                      'quarterly resilience scorecards, and mandate senior leadership attendance '
                      'at post-outage governance briefings across finance.',
  'placebo_plain': 'File ledger outage summaries inside a chronological folder, adjust CSV column '
                   'alignment, and update standard subject prefixes on database log entries.'},
 {'subsystem': 'Kafka Disk Retention Volume Headroom',
  'placebo_polished': 'Proclaim a 99.95% streaming-storage SLA pledge, issue weekly executive '
                      'broker scorecards, and institute formal leadership certification reviews '
                      'with color-coded dashboards.',
  'placebo_plain': 'Save broker volume tables into a monthly plain archive, clean up wiki link '
                   'formatting, and record incident start times in shift handoff notes.'},
 {'subsystem': 'TLS Certificate Expiry Trust Store',
  'placebo_polished': 'Ratify a four-nines security-trust executive charter, publish quarterly '
                      'board compliance scorecards, and require vice-president sign-offs on '
                      'ceremonial reliability attestations across all security teams.',
  'placebo_plain': 'Copy certificate issue dates into a plain reference sheet, reorganize security '
                   'wiki folders, and apply consistent date stamps to archived maintenance notes.'},
 {'subsystem': 'Netty Direct Off-Heap Memory Pool',
  'placebo_polished': 'Mandate a 99.98% gateway-stability charter, circulate daily color-coded '
                      'executive scorecards, and convene steering reviews to highlight P99 uptime '
                      'commitments.',
  'placebo_plain': 'Export gateway restart logs into a shared folder, align text columns in weekly '
                   'notes, and tidy chart caption labels across monitoring archives.'},
 {'subsystem': 'Postgres Dual-Table Row Lock Order',
  'placebo_polished': 'Publish a 99.95% transaction-velocity charter, distribute color-coded '
                      'executive settlement scorecards, and align engineering leaders through '
                      'structured weekly reliability briefings across every billing squad.',
  'placebo_plain': 'Record stalled transaction timestamps in a plain notebook, tidy file names '
                   'inside the database folder, and standardize bullet lists in archived team '
                   'notes.'},
 {'subsystem': 'Kubernetes InitContainer Startup Dependency',
  'placebo_polished': 'Institute a four-nines platform-recovery pledge, circulate executive '
                      'cluster-readiness scorecards, and designate senior governance sponsors to '
                      'oversee quarterly uptime charters.',
  'placebo_plain': 'Archive pod startup logs in a dated directory, update index links on the '
                   'cluster wiki, and apply uniform spacing in shift handoff summaries.'},
 {'subsystem': 'Go Worker Synchronous Channel Ring',
  'placebo_polished': 'Enact a 99.9% log-pipeline SLA mandate, present weekly color-coded '
                      'executive scorecards, and ratify formal stakeholder accountability pledges '
                      'across observability directors each quarter.',
  'placebo_plain': 'Save pipeline stop-time entries in a shared plain CSV, rename archived status '
                   'files neatly, and standardize ticket tags across weekly shift reports.'},
 {'subsystem': 'Linux VFS Mount-Namespace Lock Cycle',
  'placebo_polished': 'Champion a 99.95% compute-node reliability charter, deliver fifteen-minute '
                      'executive briefing summaries, and circulate quarterly color-coded '
                      'infrastructure scorecards to leadership.',
  'placebo_plain': 'Copy node reboot dates into a monthly text log, straighten spreadsheet column '
                   'headers, and update maintainer contact lines inside the cluster wiki.'},
 {'subsystem': 'Multi-AZ Stateless API Fleet',
  'placebo_polished': 'Proclaim a 99.99% multi-zone resilience charter, host executive board '
                      'briefings with color-coded maps, and publish quarterly P99 regional '
                      'continuity scorecards across operations.',
  'placebo_plain': 'Archive regional outage timelines inside a plain text folder, unify dashboard '
                   'tab titles, and format post-incident dates consistently across weekly team '
                   'logs.'},
 {'subsystem': 'Global Anycast DNS Traffic Failover',
  'placebo_polished': 'Ratify a 99.995% global-reachability SLA pledge, circulate fifteen-minute '
                      'executive steering scorecards, and mandate leadership sign-offs on '
                      'quarterly DNS charters.',
  'placebo_plain': 'Export regional DNS summary rows into a backup spreadsheet, tidy wiki section '
                   'numbers, and group shift handoff notes cleanly by calendar month.'},
 {'subsystem': 'Kubernetes Ingress Controller Node Pool',
  'placebo_polished': 'Mandate a 99.95% chat-connectivity executive charter, unveil color-coded '
                      'ingress scorecards, and convene weekly director alignment sessions '
                      'reviewing regional uptime targets across engineering teams.',
  'placebo_plain': 'Log ingress disconnect timestamps in a plain shared file, clean up folder '
                   'naming conventions, and refresh contact names on the operations runbook '
                   'header.'},
 {'subsystem': 'CDN Edge Origin Failover Group',
  'placebo_polished': 'Issue a four-nines broadcast-continuity mandate, circulate hourly '
                      'color-coded executive scorecards, and establish formal leadership review '
                      'boards overseeing streaming quality charters.',
  'placebo_plain': 'Save origin status exports inside a dated archive folder, tidy chart caption '
                   'spelling, and attach plain incident tags to archived broadcast log files.'}]
