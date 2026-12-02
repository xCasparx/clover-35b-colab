// clover-bd —— 自己写的区块扩散去噪（Block Diffusion）驱动
//
// 算法照 DiffuSpace 的 modeling_clover_moe.py::generate：
//   1. prompt 做一次 causal prefill
//   2. 每个块填满 mask_token，然后循环：
//        回滚 KV/GDN 状态到块起点（靠 n_rs_seq 快照）→ 整块前向 → 取 logits
//        → 屏蔽 mask_token → 贪心 argmax → softmax 置信度
//        → 置信度 > threshold 的位置提交，至少提交最自信的一个
//        直到整块定稿
//   3. 定稿的块再前向一次写进 cache，进入下一块
//
// 两种模式：
//   clover-bd -m ... -p "..."     单次生成
//   clover-bd -m ... --serve      常驻，从 stdin 读 prompt，往 stdout 写一行 JSON
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

static const int   MASK_ID   = 151669;
static const int   BLOCK     = 32;
static const float THRESHOLD = 0.95f;

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static std::string json_escape(const std::string & s) {
    std::string o;
    o.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += (char) c;
        }
    }
    return o;
}

struct Engine {
    llama_model       * model = nullptr;
    llama_context     * ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_memory_t      mem   = nullptr;
    llama_batch         batch {};
    int   n_vocab = 0;
    int   block = BLOCK;
    int   max_steps = BLOCK;
    int   n_ctx = 4096;
    bool  replay = true;        // true = 每步清空状态、整段重放（干净语义）
    float thresh = THRESHOLD;
};

static bool init(Engine & E, const std::string & path, int ngl, int n_ctx, int block,
                 float thresh, int max_steps, bool replay) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    E.model = llama_model_load_from_file(path.c_str(), mp);
    if (!E.model) return false;
    E.vocab = llama_model_get_vocab(E.model);

    auto cp = llama_context_default_params();
    cp.n_ctx    = n_ctx;
    cp.n_batch  = n_ctx;
    cp.n_ubatch = std::max(block, 256);
    cp.no_perf  = true;
    cp.n_rs_seq = (uint32_t) (block + 1);   // 块级回滚需要 >= 块大小的状态快照
    E.ctx = llama_init_from_model(E.model, cp);
    if (!E.ctx) return false;

    E.mem       = llama_get_memory(E.ctx);
    E.batch     = llama_batch_init(std::max(n_ctx, block), 0, 1);
    E.n_vocab   = llama_vocab_n_tokens(E.vocab);
    E.block     = block;
    E.thresh    = thresh;
    E.max_steps = std::min(max_steps, block);
    E.n_ctx     = n_ctx;
    E.replay    = replay;
    return true;
}

static bool generate(Engine & E, const std::string & prompt, int n_predict,
                     std::string & out_text, int & n_tokens, int & n_steps, double & secs) {
    llama_memory_clear(E.mem, true);

    std::string text = prompt;
    const char * tmpl = llama_model_chat_template(E.model, nullptr);
    if (tmpl) {
        llama_chat_message msg = { "user", prompt.c_str() };
        std::vector<char> buf(prompt.size() * 2 + 512);
        int need = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int32_t) buf.size());
        if (need > 0 && need <= (int) buf.size()) text.assign(buf.data(), need);
    }

    std::vector<llama_token> toks(text.size() + 64);
    int n_tok = llama_tokenize(E.vocab, text.c_str(), (int32_t) text.size(),
                               toks.data(), (int32_t) toks.size(), false, true);
    if (n_tok < 0) {
        toks.resize(-n_tok);
        n_tok = llama_tokenize(E.vocab, text.c_str(), (int32_t) text.size(),
                               toks.data(), (int32_t) toks.size(), false, true);
    }
    if (n_tok <= 0) return false;
    toks.resize(n_tok);
    if (n_tok + E.block >= E.n_ctx) return false;

    // 已定稿的整段序列（prompt + 之前所有块）
    std::vector<llama_token> seq = toks;
    std::vector<llama_token> out;
    std::unordered_map<int, int> hist;   // 已生成 token 的计数（惩罚用）
    int total_steps = 0;
    double t0 = now_ms();

    while ((int) out.size() < n_predict && (int) seq.size() + E.block <= E.n_ctx) {
        std::vector<llama_token> blk(E.block, MASK_ID);
        std::vector<char> pending(E.block, 1);
        int left = E.block, steps = 0;

        while (left > 0 && steps < E.max_steps) {
            const int total = (int) seq.size() + E.block;

            if (E.replay) {
                // 干净状态：清空 KV/GDN，整段（前缀 + 当前块）重放
                llama_memory_clear(E.mem, true);
            } else {
                if (!llama_memory_seq_rm(E.mem, 0, (int) seq.size(), -1)) {
                    fprintf(stderr, "[bd] seq_rm failed at pos %zu\n", seq.size());
                }
            }

            E.batch.n_tokens = total;
            for (int i = 0; i < (int) seq.size(); ++i) {
                E.batch.token[i]     = seq[i];
                E.batch.pos[i]       = i;
                E.batch.n_seq_id[i]  = 1;
                E.batch.seq_id[i][0] = 0;
                E.batch.logits[i]    = false;
            }
            for (int i = 0; i < E.block; ++i) {
                const int idx = (int) seq.size() + i;
                E.batch.token[idx]     = blk[i];
                E.batch.pos[idx]       = idx;
                E.batch.n_seq_id[idx]  = 1;
                E.batch.seq_id[idx][0] = 0;
                E.batch.logits[idx]    = pending[i] ? true : false;
            }
            if (llama_decode(E.ctx, E.batch) != 0) {
                fprintf(stderr, "[bd] decode failed\n");
                return false;
            }
            ++steps; ++total_steps;

            std::vector<llama_token> pred(E.block, MASK_ID);
            std::vector<float>       conf(E.block, 0.f);
            for (int i = 0; i < E.block; ++i) {
                if (!pending[i]) continue;
                const float * lg = llama_get_logits_ith(E.ctx, (int) seq.size() + i);
                if (!lg) continue;
                auto adj = [&](int v) -> float {
                    float x = lg[v];
                    auto it = hist.find(v);
                    if (it != hist.end() && it->second > 0) {
                        x -= 0.9f;
                        x = x > 0 ? x / 1.05f : x * 1.05f;
                    }
                    return x;
                };
                int best = -1; float bv = -INFINITY;
                for (int v = 0; v < E.n_vocab; ++v) {
                    if (v == MASK_ID) continue;
                    float x = adj(v);
                    if (x > bv) { bv = x; best = v; }
                }
                double sum = 0.0;
                for (int v = 0; v < E.n_vocab; ++v) {
                    if (v == MASK_ID) continue;
                    sum += std::exp((double) adj(v) - (double) bv);
                }
                pred[i] = best;
                conf[i] = sum > 0 ? (float) (1.0 / sum) : 0.f;
            }

            int moved = 0, argmax_i = -1; float best_c = -1.f;
            for (int i = 0; i < E.block; ++i) {
                if (!pending[i]) continue;
                if (conf[i] > best_c) { best_c = conf[i]; argmax_i = i; }
                if (conf[i] > E.thresh) { blk[i] = pred[i]; pending[i] = 0; --left; ++moved; }
            }
            if (moved == 0 && argmax_i >= 0) {
                blk[argmax_i] = pred[argmax_i];
                pending[argmax_i] = 0; --left; moved = 1;
            }
            if (moved == 0) break;
        }

        bool eog = false;
        for (int i = 0; i < E.block && (int) out.size() < n_predict; ++i) {
            if (llama_vocab_is_eog(E.vocab, blk[i])) { eog = true; break; }
            out.push_back(blk[i]);
            hist[blk[i]]++;
        }
        for (int i = 0; i < E.block; ++i) seq.push_back(blk[i]);
        if (eog) break;
    }

    secs     = (now_ms() - t0) / 1000.0;
    n_tokens = (int) out.size();
    n_steps  = total_steps;

    char piece[256];
    out_text.clear();
    for (auto t : out) {
        int n = llama_token_to_piece(E.vocab, t, piece, sizeof(piece), 0, true);
        if (n > 0) out_text.append(piece, n);
    }
    return true;
}

int main(int argc, char ** argv) {
    std::string model_path, prompt;
    int   n_predict = 512, ngl = 99, n_ctx = 4096, block = BLOCK, max_steps = BLOCK;
    float thresh = THRESHOLD;
    bool  serve = false, replay = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if      (a == "-m") model_path = next();
        else if (a == "-p") prompt     = next();
        else if (a == "-n") n_predict  = std::stoi(next());
        else if (a == "-ngl") ngl      = std::stoi(next());
        else if (a == "-c") n_ctx      = std::stoi(next());
        else if (a == "--block") block = std::stoi(next());
        else if (a == "--thresh") thresh = std::stof(next());
        else if (a == "--steps") max_steps = std::stoi(next());
        else if (a == "--serve") serve = true;
        else if (a == "--rollback") replay = false;
    }
    if (model_path.empty()) { fprintf(stderr, "need -m\n"); return 1; }

    Engine E;
    if (!init(E, model_path, ngl, n_ctx, block, thresh, max_steps, replay)) {
        fprintf(stderr, "init failed\n");
        return 1;
    }
    fprintf(stderr, "[bd] ready (block=%d thresh=%.2f ctx=%d)\n", block, thresh, n_ctx);

    if (!serve) {
        if (prompt.empty()) { fprintf(stderr, "need -p or --serve\n"); return 1; }
        std::string txt; int nt = 0, ns = 0; double sec = 0;
        if (!generate(E, prompt, n_predict, txt, nt, ns, sec)) { fprintf(stderr, "gen failed\n"); return 1; }
        printf("%s\n", txt.c_str());
        fprintf(stderr, "[bd] %d tokens, %d steps, %.1fs, %.2f tok/s\n", nt, ns, sec, nt / (sec > 0 ? sec : 1));
        return 0;
    }

    char * line = nullptr;
    size_t cap = 0;
    ssize_t len;
    while ((len = getline(&line, &cap, stdin)) > 0) {
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        if (len == 0) continue;
        std::string txt; int nt = 0, ns = 0; double sec = 0;
        bool ok = generate(E, std::string(line, len), n_predict, txt, nt, ns, sec);
        if (!ok) {
            printf("{\"error\":\"generate_failed\"}\n");
        } else {
            printf("{\"text\":\"%s\",\"tokens\":%d,\"steps\":%d,\"seconds\":%.2f}\n",
                   json_escape(txt).c_str(), nt, ns, sec);
        }
        fflush(stdout);
    }
    free(line);
    llama_batch_free(E.batch);
    llama_free(E.ctx);
    llama_model_free(E.model);
    llama_backend_free();
    return 0;
}
