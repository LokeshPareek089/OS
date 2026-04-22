# AIMM: Adaptive Intelligent Memory Management in xv6 using Logistic Regression

## Group Details
* **Lokesh Pareek** (Roll No: 2410110189)
* **Aditya Verma** (Roll No: 2410110398)
* **Atul Kumar Arya** (Roll No: 2410110088)
* **Aniket Sharma** (Roll No: 2410110516)

## Abstract
Traditional operating system memory management and paging algorithms, such as LRU and CLOCK, rely heavily on simple heuristics like page access frequency and recency ("hotness"). However, in modern tiered memory architectures and complex workloads, these heuristics fail to account for the actual penalty of swapping pages in and out of fast memory. This project introduces AIMM (Adaptive Intelligent Memory Management), a novel memory management framework implemented within the xv6 educational operating system. AIMM shifts away from rigid queue-based eviction by employing a dynamic Logistic Regression model. The model computes a continuous importance score ($S(p)$) for each page by evaluating its Age, Recency, Frequency, and importantly, its Access Overhead Latency (AOL). By utilizing a fixed-point piecewise approximation of the sigmoid function, AIMM accurately bounds outlier variables and executes intelligent, latency-aware page evictions. Benchmarking results demonstrate that AIMM outperforms standard LRU and FIFO algorithms, achieving an 86.8% hit rate and significantly reducing costly swap-outs in constrained memory environments.

## 1. Introduction
Modern computing environments increasingly rely on tiered memory systems, where fast, volatile memory (DRAM) is backed by slower, higher-capacity tiers (e.g., NVMe, CXL-attached memory). The primary challenge in such systems is deciding which memory pages should reside in the fast tier and which should be evicted to the slow tier. Historically, algorithms like Least Recently Used (LRU) or CLOCK have dictated these evictions by tracking "hotness"—how frequently or recently a page was accessed. 

However, evaluating pages purely on hotness ignores a critical factor: the **Access Overhead Latency (AOL)**. Some pages are simply more "expensive" to bring back from secondary storage than others due to interconnect overhead or hardware latency. If an algorithm evicts an expensive-to-load page just because it hasn't been used in the last few cycles, system performance severely degrades. 

This project aims to solve this limitation by implementing the AIMM algorithm directly into the kernel of the xv6 RISC-V operating system. AIMM applies a Logistic Regression model to evaluate four independent features: Frequency, Recency, Age, and AOL. By computing a unified probability score for each page, the operating system can balance historical access patterns against the physical latency costs of swapping, leading to fewer swap-outs and higher overall system throughput.

## 2. Literature Survey
This project builds upon recent advancements in tiered memory management and dynamic page allocation. The following papers were thoroughly studied and integrated into our design:

1. **"Tiered Memory Management Beyond Hotness"**  
   *Contribution:* This paper provided the foundational theory for the AIMM algorithm. It highlights the limitations of standard queue-based LRU algorithms and argues that modern memory controllers must evaluate metrics *beyond* simple hotness. The concepts of tracking page Age and Access Latency were drawn directly from this research and adapted into our logistic scoring engine.
2. **"Exploring the Design Space of Page Management"**  
   *Contribution:* This paper was instrumental in structuring the architectural implementation of the page manager within xv6. It explores the trade-offs of "Lazy Allocation" strategies, which we implemented to ensure that pages are only migrated into the fast tier when their computed importance score crosses a high-confidence threshold, minimizing memory fragmentation and overhead.

## 3. Proposed Methodology
Because the xv6 kernel does not support floating-point mathematics or standard C libraries (`libm`), the AIMM Logistic Regression model was engineered using `Q10` fixed-point arithmetic (`FP_SCALE = 1024`).

### 3.1 Feature Normalization
When a page fault occurs and the fast-memory capacity is full, AIMM scans the resident pages and dynamically normalizes their features against the maximum values present in the current process's resident set. 
* $Frequency_{norm} = (AccessCount \times 1024) / MaxFreq$
* $Recency_{norm} = 1024 - ((Ticks - LastUsed) \times 1024) / MaxRec$
* $Age_{norm} = 1024 - ((Ticks - LoadTime) \times 1024) / MaxAge$
* $AOL_{norm} = (AOL \times 1024) / MaxAOL$

### 3.2 Logistic Prediction ($Pred$)
A linear combination of the normalized features is computed using tuned weights ($W_{FREQ}=0.4, W_{REC}=0.3, W_{AGE}=0.2, W_{AOL}=0.1$). 
To prevent extreme outliers (e.g., an abnormally old page) from generating unbounded scores, the linear result is passed through an efficient piecewise fixed-point approximation of the sigmoid function:
```c
// Piecewise fixed-point Sigmoid Approximation
long x = (linear_pred - 512) * 4;
long abs_x = (x < 0) ? -x : x;
long logistic_pred = 512 + (x * 1024 / (1024 + abs_x)) / 2;
```

### 3.3 Composite Score and Eviction
The final importance score $S(p)$ is calculated by combining the squashed $Pred$ score with the explicit Latency and Frequency metrics:
$$S(p) = 0.5(Pred) + 0.3(AOL_{norm}) + 0.2(Freq_{norm})$$
The memory manager iterates through the resident set, identifying the page with the **lowest** $S(p)$ score as the victim for eviction.

## 4. Results
To evaluate the proposed methodology, a benchmark (`bench.c`) was designed within xv6 to simulate a 500-access hot/cold workload. The fast-memory capacity was strictly constrained to 5 pages. The results of the AIMM algorithms were compared against baseline operating system algorithms.

| Algorithm | Hits | Misses (Faults) | Hit Rate | Swap Outs | Avg AOL/Swap |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **LRU (Algo 2)** | 386 | 114 | 77.2% | 109 | 92 cycles |
| **CLOCK (Algo 3)** | 425 | 75 | 85.0% | 70 | 81 cycles |
| **AIMM Linear (Algo 4)** | 422 | 78 | 84.4% | 73 | 100 cycles |
| **AIMM Logistic (Algo 5)** | **434** | **66** | **86.8%** | **61** | **81 cycles** |

### Observations
1. **Outperformance of Logistic over Linear:** The Logistic model (Algo 5) achieved the highest hit rate overall. The Linear model (Algo 4) suffered from unbounded feature scaling, leading to sub-optimal evictions. Squashing the prediction with the sigmoid function stabilized the scoring matrix.
2. **Swap Reduction:** AIMM Logistic successfully identified the "hot" pages and reduced the total swap-outs to just 61, compared to LRU's massive 109 swap-outs.
3. **Latency Mitigation:** AIMM actively protected expensive pages, bringing the average AOL penalty per swap down to 81 cycles, matching or beating traditional models.

## 5. Conclusion
This project successfully demonstrates that operating system page replacement algorithms can be significantly improved by integrating basic machine learning methodologies and explicit latency tracking. By moving beyond traditional queue-based "hotness" heuristics and implementing a lightweight, fixed-point Logistic Regression model in the xv6 kernel, the AIMM algorithm achieved an 86.8% hit rate—outperforming industry standards like LRU and CLOCK. 

**Future Scope:** 
The current implementation relies on a statically weighted logistic regression model. Future development will focus on transitioning the scoring mechanism to dynamic, adaptive page predictors that can autonomously learn and adjust their weights to shifting memory access patterns in real-time.

## 6. References
[1] "Tiered Memory Management Beyond Hotness", OS Project Directory Literature.  
[2] "Exploring the Design Space of Page Management", OS Project Directory Literature.
