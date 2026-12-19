// Diagnostic only: fixed allocations and identical Q/K/V across context lengths.
// Included inside Qwen4ExpKernelTests' anonymous namespace.
void test_qsa_selector_adversarial(Context& ctx) {
    constexpr int capacity = 32772, sentinel = -777;
    auto scores = Tensor::allocate(ctx, {9, capacity}, aila::DType::f32);
    auto output = Tensor::allocate(ctx, {9, 516}, aila::DType::s32);
    auto counts = Tensor::allocate(ctx, {9, 2}, aila::DType::s32);
    struct Drain { Context& c; ~Drain() { try { c.synchronize(); } catch (...) {} } } drain{ctx};
    const auto live = ctx.device_allocation_count();
    std::mt19937 rng(61001);
    auto fill = [&](std::vector<float>& values, int pattern) {
        for (size_t i = 0; i < values.size(); ++i) {
            switch (pattern) {
            case 0: values[i] = sycl::bit_cast<float>(std::uint32_t(rng())); break;
            case 1: values[i] = 1.0f; break;
            case 2: values[i] = sycl::bit_cast<float>(0x3f800000U + std::uint32_t(i % 11)); break;
            case 3: {
                const std::uint32_t bits[] = {0U, 0x80000000U, 0x7fc00001U, 0xffc00002U,
                    0x7f800000U, 0xff800000U, 1U, 0x80000001U};
                values[i] = sycl::bit_cast<float>(bits[i % 8]); break;
            }
            case 4: values[i] = float(int(i % 67) - 33); break;
            default: values[i] = sycl::bit_cast<float>(0x7fc00001U); break;
            }
        }
    };
    int cases = 0;
    for (int n : {0, 1, 511, 512, 513, 514, 515, 536, 1023, 1024, 2048, 2049, 8191, 8192, 8193, 16384, 32767, 32768, 32769}) {
        for (int pattern = 0; pattern < 6; ++pattern) {
            std::vector<float> host(std::max(1, n)); fill(host, pattern);
            ctx.memcpy_h2d(scores.data(), host.data(), host.size() * sizeof(float));
            for (int tail = 0; tail < 4; ++tail) {
                for (int topk : {1, 31, 512}) {
                    std::vector<int> got(516, sentinel), ref(516, sentinel);
                    ctx.memcpy_h2d(output.data(), got.data(), got.size() * sizeof(int));
                    const int actual = ops::qsa_select_topk_blocks(ctx, scores, n, topk, n * 4 + tail, 4, output);
                    const int expected = ops::qsa_select_topk_blocks_host(host.data(), n, topk, n * 4 + tail, 4, ref.data());
                    ctx.memcpy_d2h(got.data(), output.data(), got.size() * sizeof(int));
                    if (actual != expected || got != ref)
                        throw std::runtime_error("QSA adversarial single: n=" + std::to_string(n) +
                            " pattern=" + std::to_string(pattern) + " tail=" + std::to_string(tail) + " k=" + std::to_string(topk));
                    ++cases;
                }
            }
        }
    }
    for (int start : {0, 2044, 2048, 2052, 4091, 8187, 32763, 65527, 131063, 131067}) {
        for (int pattern = 0; pattern < 6; ++pattern) {
            constexpr int rows = 9, topk = 512, stride = topk + 4;
            const int score_stride = (start + rows) / 4 + 3;
            std::vector<float> host(rows * score_stride); fill(host, pattern);
            std::vector<int> got(rows * stride, sentinel), ref = got;
            std::vector<int> valid(rows * 2, sentinel);
            ctx.memcpy_h2d(scores.data(), host.data(), host.size() * sizeof(float));
            ctx.memcpy_h2d(output.data(), got.data(), got.size() * sizeof(int));
            ops::qsa_select_topk_blocks_batched(ctx, scores, output, rows, score_stride, start, topk, 4, &counts);
            ctx.memcpy_d2h(got.data(), output.data(), got.size() * sizeof(int));
            ctx.memcpy_d2h(valid.data(), counts.data(), valid.size() * sizeof(int));
            for (int row = 0; row < rows; ++row) {
                const int length = start + row + 1;
                const int expected = ops::qsa_select_topk_blocks_host(host.data() + row * score_stride,
                    length / 4, topk, length, 4, ref.data() + row * stride);
                if (valid[2 * row] != expected || valid[2 * row + 1] != length % 4)
                    throw std::runtime_error("QSA adversarial valid counts");
            }
            if (got != ref) throw std::runtime_error("QSA adversarial batch start=" + std::to_string(start) + " pattern=" + std::to_string(pattern));
            ++cases;
        }
    }
    // Regression: high-concurrency (q=1024, stride=768, start=2048) heavy-tie stress
    // reproduces the former slm_meta[4] read-write barrier deadlock in qsa_radix_select_blocks_12bit_fast.
    {
        constexpr int q_rows = 1024, q_stride = 768, q_start = 2048, topk = 512, out_stride = topk + 4;
        auto q_scores = Tensor::allocate(ctx, {q_rows, q_stride}, aila::DType::f32);
        auto q_out = Tensor::allocate(ctx, {q_rows, out_stride}, aila::DType::s32);
        auto q_cnt = Tensor::allocate(ctx, {q_rows, 2}, aila::DType::s32);
        std::vector<float> h_scores(static_cast<size_t>(q_rows) * q_stride);
        std::vector<int> h_out(static_cast<size_t>(q_rows) * out_stride, sentinel);
        std::vector<int> h_ref(out_stride, sentinel);
        std::vector<int> h_cnt(static_cast<size_t>(q_rows) * 2, sentinel);
        // 3 tie patterns: all-equal (eq_total > ties_needed), exact-fit boundary (eq_total == ties_needed),
        // and 11-way ties (eq_total < ties_needed).
        for (int tmode = 0; tmode < 3; ++tmode) {
            for (int r = 0; r < q_rows; ++r) {
                float* row = h_scores.data() + static_cast<size_t>(r) * q_stride;
                const int nb = (q_start + r + 1) / 4;
                for (int c = 0; c < q_stride; ++c) {
                    if (tmode == 0) {
                        row[c] = 1.0f;
                    } else if (tmode == 1) {
                        // First 500 blocks > threshold, next 12 blocks == threshold (eq_total == ties_needed == 12), rest < threshold
                        row[c] = (c < 500) ? 2.0f : ((c < 512) ? 1.0f : -1.0f);
                    } else {
                        row[c] = sycl::bit_cast<float>(0x3f800000U + std::uint32_t((c + r) % 11));
                    }
                }
                (void)nb;
            }
            ctx.memcpy_h2d(q_scores.data(), h_scores.data(), h_scores.size() * sizeof(float));
            std::fill(h_out.begin(), h_out.end(), sentinel);
            ctx.memcpy_h2d(q_out.data(), h_out.data(), h_out.size() * sizeof(int));
            ops::qsa_select_topk_blocks_batched(ctx, q_scores, q_out, q_rows, q_stride, q_start, topk, 4, &q_cnt);
            ctx.memcpy_d2h(h_out.data(), q_out.data(), h_out.size() * sizeof(int));
            ctx.memcpy_d2h(h_cnt.data(), q_cnt.data(), h_cnt.size() * sizeof(int));
            for (int r : {0, 1, 15, 255, 511, 1022, 1023}) {
                const int length = q_start + r + 1;
                std::fill(h_ref.begin(), h_ref.end(), sentinel);
                const int expected = ops::qsa_select_topk_blocks_host(
                    h_scores.data() + static_cast<size_t>(r) * q_stride,
                    length / 4, topk, length, 4, h_ref.data());
                if (h_cnt[2 * r] != expected || h_cnt[2 * r + 1] != length % 4)
                    throw std::runtime_error("QSA adversarial q=1024 valid count mismatch tmode=" + std::to_string(tmode));
                const int* got_row = h_out.data() + static_cast<size_t>(r) * out_stride;
                if (!std::equal(h_ref.begin(), h_ref.end(), got_row))
                    throw std::runtime_error("QSA adversarial q=1024 ids mismatch tmode=" + std::to_string(tmode) + " row=" + std::to_string(r));
            }
            ++cases;
        }
        ctx.synchronize();
    }
    if (ctx.device_allocation_count() != live) throw std::runtime_error("QSA selector allocated USM");
    std::cout << "[QSA SELECTOR PASS] cases=" << cases << " exact_ids=1 sentinel_guards=1 hot_allocations=0\n";
}

void test_qsa_selector_batches(Context& ctx, bool profile_only) {
    std::cout << std::unitbuf;
    int cases = 0;
    for (int start : {2044, 2052, 2143, 4095, 8191, 32767, 65535, 131008, 131071}) {
        for (int rows : {4, 64}) {
            if (profile_only && (start != 32767 || rows != 4)) continue;
            constexpr int topk = 512, stride = topk + 4;
            const int blocks = (start + rows) / 4;
            auto scores = Tensor::allocate(ctx, {rows, blocks}, aila::DType::f32);
            auto ids = Tensor::allocate(ctx, {rows, stride}, aila::DType::s32);
            struct Drain { Context& c; ~Drain() { try { c.synchronize(); } catch (...) {} } } drain{ctx};
            std::mt19937 rng(61002);
            std::vector<float> host(rows * blocks);
            for (auto& x : host) x = float(rng() % 100003) * 0.001f;
            ctx.memcpy_h2d(scores.data(), host.data(), host.size() * sizeof(float));
            auto run = [&] { ops::qsa_select_topk_blocks_batched(ctx, scores, ids, rows, blocks, start, topk, 4, nullptr); };
            for (int i = 0; i < (profile_only ? 1 : 5); ++i) run();
            ctx.synchronize();
            std::vector<int> got(rows * stride), ref(rows * stride);
            ctx.memcpy_d2h(got.data(), ids.data(), got.size() * sizeof(int));
            for (int row = 0; row < rows; ++row) {
                const int length = start + row + 1;
                const int n = ops::qsa_select_topk_blocks_host(host.data() + row * blocks, length / 4,
                    topk, length, 4, ref.data() + row * stride);
                for (int j = 0; j < n + length % 4; ++j)
                    if (got[row * stride + j] != ref[row * stride + j]) throw std::runtime_error("QSA batch benchmark IDs");
            }
            for (int round = 0; round < 3; ++round) {
                if (profile_only) { run(); ctx.synchronize(); continue; }
                std::vector<double> times;
                for (int i = 0; i < 20; ++i) {
                    const auto begin = std::chrono::steady_clock::now(); run(); ctx.synchronize();
                    times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count());
                }
                std::sort(times.begin(), times.end());
                const auto begin = std::chrono::steady_clock::now();
                for (int i = 0; i < 20; ++i) run();
                ctx.synchronize();
                const double queued = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() / 20;
                std::cout << "[QSA BATCH COST] {\"start\":" << start << ",\"rows\":" << rows << ",\"round\":" << round
                    << ",\"median_us\":" << (times[9] + times[10]) / 2 << ",\"p10_us\":" << times[2]
                    << ",\"p90_us\":" << times[18] << ",\"queued_wall_us\":" << queued << "}\n";
            }
            ++cases;
        }
    }
    std::cout << "[QSA BATCH END] cases=" << cases << " exact_ids=1 profile_only=" << profile_only << "\n";
}

void test_qsa_decode_cost_curve(Context& ctx) {
    std::cout << std::unitbuf;
    constexpr int capacity=32768, heads=24, kvHeads=2, dim=256, topk=512;
    std::mt19937 rng(20261001);
    std::uniform_real_distribution<float> dist(-0.25f,0.25f);
    std::vector<bf16> qh(heads*dim), kh(kvHeads*capacity*dim), vh(kh.size());
    std::vector<bf16> iqh(4*128), ckh((capacity/4)*128);
    for(auto* values:{&qh,&kh,&vh,&iqh,&ckh}) for(auto& v:*values)v=bf16(dist(rng));
    auto alloc=[&](std::vector<int64_t> shape, aila::DType type=aila::DType::bf16){return Tensor::allocate(ctx,shape,type);};
    auto q=alloc({1,heads*dim}), k=alloc({kvHeads,capacity,dim}), v=alloc({kvHeads,capacity,dim});
    auto out=alloc({1,heads*dim}), iq=alloc({4,128}), ck=alloc({capacity/4,128});
    auto scores=alloc({capacity/4},aila::DType::f32);
    auto ids=alloc({topk+4},aila::DType::s32);
    auto attnScores=alloc({heads,capacity},aila::DType::f32);
    auto partials=alloc({heads,(capacity+127)/128,272},aila::DType::f32);
    struct Drain {Context& c;~Drain(){try{c.synchronize();}catch(...){}}} drain{ctx};
    ctx.memcpy_h2d(q.data(),qh.data(),qh.size()*sizeof(bf16));
    ctx.memcpy_h2d(k.data(),kh.data(),kh.size()*sizeof(bf16));
    ctx.memcpy_h2d(v.data(),vh.data(),vh.size()*sizeof(bf16));
    ctx.memcpy_h2d(iq.data(),iqh.data(),iqh.size()*sizeof(bf16));
    ctx.memcpy_h2d(ck.data(),ckh.data(),ckh.size()*sizeof(bf16));
    const auto live=ctx.device_allocation_count();
    for(int length:{512,2048,2051,2052,2056,2146,4096,8192,32768}) {
        const int blocks=length/4;
        const bool sparse=blocks>topk;
        auto score=[&]{ops::qsa_compute_block_scores_compressed(ctx,iq,ck,scores,blocks);};
        auto select=[&]{return ops::qsa_select_topk_blocks(ctx,scores,blocks,topk,length,4,ids);};
        score();const int selected=select();ctx.synchronize();
        std::vector<float> sh(blocks);std::vector<int> ih(selected+length%4), ref(ih.size());
        ctx.memcpy_d2h(sh.data(),scores.data(),sh.size()*sizeof(float));
        ctx.memcpy_d2h(ih.data(),ids.data(),ih.size()*sizeof(int));
        const int expected=ops::qsa_select_topk_blocks_host(sh.data(),blocks,topk,length,4,ref.data());
        if(expected!=selected || ih!=ref)throw std::runtime_error("QSA cost probe selection mismatch");
        auto attention=[&](bool indexed) {
            ops::attention_decode(ctx,q,k,v,out,attnScores,heads,kvHeads,dim,length,
                &partials,nullptr,nullptr,0,indexed?ids.data_as<int>():nullptr,indexed?selected:0);
        };
        // CPU f64 reference for one query head from each KV group; all outputs finite.
        auto verify=[&](bool indexed) {
            attention(indexed);ctx.synchronize();
            std::vector<bf16> got(heads*dim);ctx.memcpy_d2h(got.data(),out.data(),got.size()*sizeof(bf16));
            for(auto x:got)if(!std::isfinite(float(x)))throw std::runtime_error("QSA cost probe nonfinite");
            std::vector<int> active;
            if(indexed){for(int b=0;b<selected;++b)for(int j=0;j<4;++j)active.push_back(ih[b]*4+j);for(int j=0;j<length%4;++j)active.push_back(ih[selected+j]);}
            else for(int j=0;j<length;++j)active.push_back(j);
            double error=0;
            for(int h:{0,12}) {
                const int kv=h/12;std::vector<double> logits(active.size());double mx=-1e100,sum=0;
                for(size_t t=0;t<active.size();++t){double dot=0;for(int d=0;d<dim;++d)dot+=double(qh[h*dim+d])*double(kh[(size_t(kv)*capacity+active[t])*dim+d]);logits[t]=dot/16;mx=std::max(mx,logits[t]);}
                for(auto& x:logits){x=std::exp(x-mx);sum+=x;}
                for(int d=0;d<dim;++d){double value=0;for(size_t t=0;t<active.size();++t)value+=logits[t]*double(vh[(size_t(kv)*capacity+active[t])*dim+d]);error=std::max(error,std::abs(double(got[h*dim+d])-value/sum));}
            }
            if(error>2e-4)throw std::runtime_error("QSA cost probe CPU error="+std::to_string(error));
            std::cout<<"[QSA CHECK] length="<<length<<" indexed="<<indexed<<" selected="<<selected<<" max_abs="<<error<<" reference_heads=2 finite_heads=24\n";
        };
        verify(false);verify(true);
        auto measure=[&](const char* name,auto&& fn) {
            for(int i=0;i<5;++i)fn();ctx.synchronize();
            for(int round=0;round<3;++round) {
                std::vector<double> times;
                for(int i=0;i<20;++i){auto start=std::chrono::steady_clock::now();fn();ctx.synchronize();times.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count());}
                std::sort(times.begin(),times.end());
                auto start=std::chrono::steady_clock::now();for(int i=0;i<20;++i)fn();ctx.synchronize();
                const double queued=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/20;
                std::cout<<"[QSA COST] {\"length\":"<<length<<",\"stage\":\""<<name<<"\",\"round\":"<<round
                    <<",\"median_us\":"<<(times[9]+times[10])/2<<",\"p10_us\":"<<times[2]<<",\"p90_us\":"<<times[18]<<",\"queued_wall_us\":"<<queued<<"}\n";
            }
        };
        measure("score",score);measure("select",select);
        measure("dense_attention",[&]{attention(false);});
        measure("selected_attention",[&]{attention(true);});
        measure("routed_post_projection",[&]{if(sparse){score();select();}attention(sparse);});
        if(ctx.device_allocation_count()!=live)throw std::runtime_error("QSA cost probe live USM changed");
    }
    std::cout<<"[QSA COST END] model_free=1 device_time_measured=0 projections_norm_compression_excluded=1\n";
}

void test_qsa_512k_bench(Context& ctx) {
    std::cout << std::unitbuf;
    constexpr int kMaxSeq = 524288;
    constexpr int kMaxBlocks = kMaxSeq / 4; // 131072
    constexpr int kTopK = 512;
    constexpr int kOutStride = kTopK + 4;
    constexpr int kMaxRows = 128;

    auto q_batched = Tensor::allocate(ctx, {kMaxRows, 4 * 128}, aila::DType::bf16);
    auto comp_k = Tensor::allocate(ctx, {kMaxBlocks, 128}, aila::DType::bf16);
    auto scores = Tensor::allocate(ctx, {kMaxRows, kMaxBlocks}, aila::DType::f32);
    auto out_blocks = Tensor::allocate(ctx, {kMaxRows, kOutStride}, aila::DType::s32);
    auto valid_counts = Tensor::allocate(ctx, {kMaxRows, 2}, aila::DType::s32);
    struct Drain { Context& c; ~Drain() { try { c.synchronize(); } catch (...) {} } } drain{ctx};

    std::mt19937 rng(512000);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<bf16> qh(size_t(kMaxRows) * 512), ckh(size_t(kMaxBlocks) * 128);
    for (auto& v : qh) v = bf16(dist(rng));
    for (auto& v : ckh) v = bf16(dist(rng));
    ctx.memcpy_h2d(q_batched.data(), qh.data(), qh.size() * sizeof(bf16));
    ctx.memcpy_h2d(comp_k.data(), ckh.data(), ckh.size() * sizeof(bf16));
    ctx.synchronize();

    // 1. SYCL Batched Prefill (rows=128) & DFlash2 Verify (rows=8) benchmark + exact parity
    for (int rows : {8, 128}) {
        for (int start_pos : {32768, 131072, 262144, 491520}) {
            const int max_complete = (start_pos + rows) / 4;

            ops::qsa_compute_block_scores_compressed_batched(ctx, q_batched, comp_k, scores, rows, max_complete, 4, start_pos);
            ops::qsa_select_topk_blocks_batched(ctx, scores, out_blocks, rows, max_complete, start_pos, kTopK, 4, &valid_counts);
            ctx.synchronize();

            std::vector<float> row_sc(max_complete);
            std::vector<int> row_got(kOutStride), row_ref(kOutStride);
            for (int r : {0, rows - 1}) {
                ctx.memcpy_d2h(row_sc.data(), scores.data_as<float>() + size_t(r) * max_complete, size_t(max_complete) * sizeof(float));
                ctx.memcpy_d2h(row_got.data(), out_blocks.data_as<int>() + size_t(r) * kOutStride, size_t(kOutStride) * sizeof(int));
                const int len = start_pos + r + 1;
                const int nsel = ops::qsa_select_topk_blocks_host(row_sc.data(), len / 4, kTopK, len, 4, row_ref.data());
                for (int j = 0; j < nsel + (len % 4); ++j) {
                    if (row_got[j] != row_ref[j]) {
                        throw std::runtime_error("512K SYCL select mismatch rows=" + std::to_string(rows) +
                            " start=" + std::to_string(start_pos) + " r=" + std::to_string(r) + " j=" + std::to_string(j));
                    }
                }
            }

            constexpr int kIters = 10;
            for (int i = 0; i < 3; ++i) {
                ops::qsa_compute_block_scores_compressed_batched(ctx, q_batched, comp_k, scores, rows, max_complete, 4, start_pos);
                ops::qsa_select_topk_blocks_batched(ctx, scores, out_blocks, rows, max_complete, start_pos, kTopK, 4, &valid_counts);
            }
            ctx.synchronize();
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i)
                ops::qsa_compute_block_scores_compressed_batched(ctx, q_batched, comp_k, scores, rows, max_complete, 4, start_pos);
            ctx.synchronize();
            const double score_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;

            t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i)
                ops::qsa_select_topk_blocks_batched(ctx, scores, out_blocks, rows, max_complete, start_pos, kTopK, 4, &valid_counts);
            ctx.synchronize();
            const double sel_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;

            std::cout << "[512K SYCL] rows=" << rows << " start=" << start_pos
                      << " score_us=" << score_us << " select_us=" << sel_us
                      << " total_us=" << (score_us + sel_us)
                      << " (x10L_ms=" << ((score_us + sel_us) * 10.0 / 1000.0) << ")\n";
        }
    }

    // 2. Aurex L0 Decode (append_qsa_score_and_select_blocks_ctrl_l0) benchmark + exact parity
    auto& actx = ctx.aurex();
    auto ze_dev = actx.ze_device();
    auto ze_ctx = actx.ze_context();
    auto ze_q = actx.ze_compute_queue();
    auto ctrl_dev = Tensor::allocate(ctx, {4 * (int)sizeof(aurex::GraphControl)}, aila::DType::u8);
    auto* d_ctrl = reinterpret_cast<aurex::GraphControl*>(ctrl_dev.data());

    for (int rows : {1, 2, 4}) {
        for (int seq_len : {32768, 131072, 262144, 491520}) {
            std::vector<aurex::GraphControl> hctrl(rows);
            for (int r = 0; r < rows; ++r) {
                hctrl[r] = aurex::GraphControl{};
                hctrl[r].seq_len = seq_len + r;
            }
            ctx.memcpy_h2d(d_ctrl, hctrl.data(), rows * sizeof(aurex::GraphControl));
            ctx.synchronize();

            ctx.queue().memset(scores.data(), 0, size_t(rows) * kMaxBlocks * sizeof(float));
            ctx.queue().memset(out_blocks.data(), 0x7f, size_t(rows) * kOutStride * sizeof(int));
            ctx.synchronize();
            ze_command_list_desc_t cl_desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, actx.compute_ordinal(), 0};
            ze_command_list_handle_t cl = nullptr;
            if (zeCommandListCreate(ze_ctx, ze_dev, &cl_desc, &cl) != ZE_RESULT_SUCCESS)
                throw std::runtime_error("zeCommandListCreate failed");
            aurex::detail::append_qsa_score_and_select_blocks_ctrl_l0(
                actx, cl,
                q_batched.data_as<bf16>(),
                comp_k.data_as<bf16>(),
                scores.data_as<float>(),
                out_blocks.data_as<int32_t>(),
                d_ctrl, rows, kMaxBlocks, kTopK);
            if (zeCommandListClose(cl) != ZE_RESULT_SUCCESS) throw std::runtime_error("zeCommandListClose failed");

            if (zeCommandQueueExecuteCommandLists(ze_q, 1, &cl, nullptr) != ZE_RESULT_SUCCESS) throw std::runtime_error("zeExec failed");
            zeCommandQueueSynchronize(ze_q, UINT64_MAX);

            for (int r = 0; r < rows; ++r) {
                const int len = seq_len + r;
                const int nblk = len / 4;
                std::vector<float> rsc(nblk);
                std::vector<int> rgot(kOutStride), rref(kOutStride);
                ctx.memcpy_d2h(rsc.data(), scores.data_as<float>() + size_t(r) * kMaxBlocks, size_t(nblk) * sizeof(float));
                ctx.memcpy_d2h(rgot.data(), out_blocks.data_as<int>() + size_t(r) * kOutStride, size_t(kOutStride) * sizeof(int));
                const int nsel = ops::qsa_select_topk_blocks_host(rsc.data(), nblk, kTopK, len, 4, rref.data());
                for (int j = 0; j < nsel + (len % 4); ++j) {
                    if (rgot[j] != rref[j]) {
                        zeCommandListDestroy(cl);
                        throw std::runtime_error("512K L0 select mismatch rows=" + std::to_string(rows) +
                            " seq=" + std::to_string(seq_len) + " r=" + std::to_string(r) + " j=" + std::to_string(j));
                    }
                }
            }

            for (int i = 0; i < 3; ++i) {
                if (zeCommandQueueExecuteCommandLists(ze_q, 1, &cl, nullptr) != ZE_RESULT_SUCCESS) throw std::runtime_error("zeExec failed");
                if (zeCommandQueueSynchronize(ze_q, UINT64_MAX) != ZE_RESULT_SUCCESS) throw std::runtime_error("zeSync failed");
            }
            constexpr int kL0Iters = 20;
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kL0Iters; ++i) {
                if (zeCommandQueueExecuteCommandLists(ze_q, 1, &cl, nullptr) != ZE_RESULT_SUCCESS) throw std::runtime_error("zeExec failed");
                if (zeCommandQueueSynchronize(ze_q, UINT64_MAX) != ZE_RESULT_SUCCESS) throw std::runtime_error("zeSync failed");
            }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kL0Iters;
            zeCommandListDestroy(cl);

            std::vector<float> dbg_sc(4);
            std::vector<int> dbg_id(4);
            ctx.memcpy_d2h(dbg_sc.data(), scores.data(), 16);
            ctx.memcpy_d2h(dbg_id.data(), out_blocks.data(), 16);
            std::cout << "[512K L0] rows=" << rows << " seq=" << seq_len
                      << " fused_us=" << us << " (x10L_ms=" << (us * 10.0 / 1000.0)
                      << ") sc0=" << dbg_sc[0] << " sc1=" << dbg_sc[1] << " id0=" << dbg_id[0] << " id1=" << dbg_id[1] << "\n";
        }
    }
}
