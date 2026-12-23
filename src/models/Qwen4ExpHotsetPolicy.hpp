#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

// Strata's per-layer frequency/hysteresis policy. Compute placement never feeds
// this policy: every actual router contribution is observed, including CPU misses.
struct Qwen4ExpHotsetPolicy {
    struct Swap { int incoming, outgoing; float gain; };
    int layers = 0, experts = 0;
    std::vector<float> usage;
    std::vector<uint64_t> decode, prefill, unique;
    std::vector<int> ranking;
    // Prompt statistics are local to the current prefill, unlike export counts.
    std::vector<float> prompt_usage, previous_prompt, prompt_mass;
    bool collecting_prompt = false;
    int prompt_rows = 0;

    // Keep the profile identity shared by the legacy cache and the adaptive
    // resident path. It binds a ranking to the original NF4 expert ordering,
    // geometry, nested-code layout, and sampled source bytes.
    template <typename LayerWeightRange>
    static std::string MakeIdentity(const LayerWeightRange& layer_weights,
                                    int layers, int experts, int hidden_size,
                                    int intermediate_size, int blocksize,
                                    bool compact_nested) {
        uint64_t hash=1469598103934665603ULL;
        auto bytes=[&](const uint8_t* p,size_t n){for(size_t i=0;i<n;++i){hash^=p[i];hash*=1099511628211ULL;}};
        for(const auto& lw:layer_weights) for(const auto* w:{&lw.gate_up,&lw.down}) {
            for(const auto* view:{&w->packed_weight,&w->absmax,&w->quant_map,&w->nested_absmax,&w->nested_quant_map}) {
                const uint64_t n=view->bytes;bytes(reinterpret_cast<const uint8_t*>(&n),sizeof(n));
                if(view->valid()) {const size_t sample=std::min<size_t>(4096,n);
                    bytes(view->ptr,sample); if(n>sample)bytes(view->ptr+n-sample,sample);}
            }
            bytes(reinterpret_cast<const uint8_t*>(&w->quant_state.nested_offset),sizeof(w->quant_state.nested_offset));
            bytes(reinterpret_cast<const uint8_t*>(&w->quant_state.nested_blocksize),sizeof(w->quant_state.nested_blocksize));
        }
        return "nf4-original-expert-order-"+std::to_string(layers)+"x"+std::to_string(experts)+
            "-"+std::to_string(hidden_size)+"x"+std::to_string(intermediate_size)+"-b"+std::to_string(blocksize)+
            "-nested"+std::to_string(int(compact_nested))+"-sample-fnv64-"+std::to_string(hash);
    }

    void Init(int l, int e) {
        layers=l; experts=e; const int n=l*e;
        usage.assign(n,0); decode.assign(n,0); prefill.assign(n,0); unique.assign(n,0);
        ranking.resize(n); std::iota(ranking.begin(),ranking.end(),0);
        prompt_usage.assign(n,0); previous_prompt.assign(n,0); prompt_mass.assign(l,0);
        collecting_prompt=false; prompt_rows=0;
    }
    void BeginPrompt() {
        std::fill(prompt_usage.begin(),prompt_usage.end(),0);
        std::fill(prompt_mass.begin(),prompt_mass.end(),0);
        collecting_prompt=true; prompt_rows=0;
    }
    void ObservePrompt(int layer,const int* ids,int rows,int topk) {
        // Token-based half-life: invariant to prefill chunk boundaries. One
        // layer-sized decay plus O(rows*topk) work, no token*expert scan.
        const float decay=std::exp2(-1.0f/128.0f);
        const float batch_decay=std::pow(decay,float(rows));
        const int base=layer*experts;
        for(int e=0;e<experts;++e)prompt_usage[base+e]*=batch_decay;
        prompt_mass[layer]*=batch_decay;
        float weight=1;
        for(int row=rows-1;row>=0;--row,weight*=decay) {
            prompt_mass[layer]+=weight;
            for(int rank=0;rank<topk;++rank)prompt_usage[base+ids[row*topk+rank]]+=weight;
        }
        if(layer==0)prompt_rows+=rows;
    }
    float SeedFromPrompt() {
        float similarity_sum=0;
        for(int l=0;l<layers;++l) {
            float dot=0,a2=0,b2=0;const int base=l*experts;
            if(prompt_mass[l]<=0)continue;
            for(int e=0;e<experts;++e) {const int k=base+e;
                prompt_usage[k]/=prompt_mass[l];
                dot+=prompt_usage[k]*previous_prompt[k];
                a2+=prompt_usage[k]*prompt_usage[k];b2+=previous_prompt[k]*previous_prompt[k];
            }
            // Retain learned decode usage for a repeated/similar prompt. Squared
            // cosine discounts stale knowledge on a domain switch. No future
            // decode labels or CPU/GPU placement enter this decision.
            const float similarity=a2>0 && b2>0?std::clamp(dot*dot/(a2*b2),0.0f,1.0f):0;
            similarity_sum+=similarity;
            for(int e=0;e<experts;++e) {const int k=base+e;
                usage[k]=similarity*usage[k]+(1-similarity)*(4.0f/0.3f)*prompt_usage[k];
                previous_prompt[k]=prompt_usage[k];
            }
        }
        collecting_prompt=false;
        return similarity_sum/std::max(1,layers);
    }
    void Observe(int layer, const int* ids, int rows, int topk,bool is_prefill=false) {
        std::array<bool,512> seen{};
        if(experts>512)throw std::invalid_argument("Hotset expert dimension");
        for(int i=0;i<rows*topk;++i) {
            if(ids[i]<0 || ids[i]>=experts)throw std::invalid_argument("Invalid hotset route");
            const int k=layer*experts+ids[i];
            if(rows==1 && !is_prefill) {++decode[k]; usage[k]+=1;} else ++prefill[k];
            if(!seen[ids[i]]) {++unique[k]; seen[ids[i]]=true;}
        }
    }
    std::vector<Swap> Select(const std::vector<int>& resident, int limit, bool handoff=false,
                             const std::vector<float>* values=nullptr) const {
        const auto& scores=values?*values:usage;
        std::vector<Swap> result;
        for(int l=0;l<layers;++l) {
            std::vector<int> candidates,victims;
            for(int e=0;e<experts;++e) {const int k=l*experts+e;
                if(resident[k]>=0)victims.push_back(k);
                else if(scores[k]>0 && (handoff || scores[k]>=2.0f))candidates.push_back(k);
            }
            auto hotter=[&](int a,int b){return scores[a]!=scores[b]?scores[a]>scores[b]:a<b;};
            auto colder=[&](int a,int b){return scores[a]!=scores[b]?scores[a]<scores[b]:a<b;};
            std::sort(candidates.begin(),candidates.end(),hotter);
            std::sort(victims.begin(),victims.end(),colder);
            for(size_t i=0;i<std::min(candidates.size(),victims.size());++i) {
                const float gain=scores[candidates[i]]-scores[victims[i]];
                if(gain<=0 || (!handoff && gain<1.5f))break;
                result.push_back({candidates[i],victims[i],gain});
            }
        }
        std::sort(result.begin(),result.end(),[](const Swap& a,const Swap& b){
            return a.gain!=b.gain?a.gain>b.gain:a.incoming<b.incoming;});
        if(result.size()>size_t(limit))result.resize(limit);
        return result;
    }
    void Decay() {for(float& v:usage)v*=0.7f;}
    // Merge another stage's routing counts into this policy. Pipeline stages
    // observe disjoint layer ranges but export one full-model profile, so the
    // head must combine every follower before writing the file.
    bool MergeFrom(const Qwen4ExpHotsetPolicy& other) {
        if(layers!=other.layers || experts!=other.experts ||
           decode.size()!=other.decode.size() || prefill.size()!=other.prefill.size() ||
           unique.size()!=other.unique.size()) return false;
        for(size_t i=0;i<decode.size();++i) {
            decode[i]+=other.decode[i];
            prefill[i]+=other.prefill[i];
            unique[i]+=other.unique[i];
        }
        return true;
    }
    void Save(const std::string& path,const std::string& identity) const {
        std::ofstream out(path);if(!out)throw std::runtime_error("Cannot write hotset profile");
        std::vector<int> order=ranking;
        std::sort(order.begin(),order.end(),[&](int a,int b){
            if(decode[a]!=decode[b])return decode[a]>decode[b];
            return prefill[a]!=prefill[b]?prefill[a]>prefill[b]:a<b;});
        out<<"AILA_Q4E_HOTSET 1\n"<<identity<<'\n'<<layers<<' '<<experts<<' '<<order.size()<<'\n';
        for(int k:order)out<<k<<' '<<decode[k]<<' '<<prefill[k]<<' '<<unique[k]<<'\n';
        if(!out)throw std::runtime_error("Incomplete hotset profile write");
    }
    void Load(const std::string& path,const std::string& identity) {
        std::ifstream in(path);std::string magic,id;int version=0,l=0,e=0,n=0;
        if(!in)throw std::runtime_error("Cannot open hotset profile: "+path);
        if(!(in>>magic>>version>>id>>l>>e>>n))
            throw std::runtime_error("Invalid hotset profile header: "+path);
        if(magic!="AILA_Q4E_HOTSET" || version!=1)
            throw std::runtime_error("Unsupported hotset profile format: "+path);
        if(id!=identity)
            throw std::runtime_error("Hotset profile model identity mismatch: "+path);
        if(l!=layers || e!=experts || n!=layers*experts)
            throw std::runtime_error("Hotset profile dimensions mismatch: "+path);
        std::vector<int> order;std::vector<bool> seen(n,false);
        for(int i=0;i<n;++i) {int key;uint64_t d,p,u;
            if(!(in>>key>>d>>p>>u) || key<0 || key>=n || seen[key])
                throw std::runtime_error("Invalid/duplicate hotset profile key");
            seen[key]=true;order.push_back(key);
        }
        std::string trailing;if(in>>trailing)throw std::runtime_error("Trailing hotset profile data");
        ranking=std::move(order);
        // Offline counts rank the initial tier; online usage starts empty (Strata).
    }
};
