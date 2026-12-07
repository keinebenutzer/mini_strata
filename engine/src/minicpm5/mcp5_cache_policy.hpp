#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
namespace strata::minicpm5 {
// Rank by routed token rows, not expert ID or first appearance. Never admit
// unobserved experts and break ties deterministically.
inline std::vector<int> hot_experts(const std::vector<uint64_t>& counts,size_t cap) {
    std::vector<int> ids;
    for(size_t i=0;i<counts.size();++i)if(counts[i])ids.push_back(int(i));
    std::sort(ids.begin(),ids.end(),[&](int a,int b){return counts[a]!=counts[b]?counts[a]>counts[b]:a<b;});
    if(ids.size()>cap)ids.resize(cap);
    return ids;
}
} // namespace strata::minicpm5
