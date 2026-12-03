// reftok <gguf> <dir> : for each *.txt, parse_special 0/1 -> name\tps\t1\tids  (add_special per model metadata)
// reftok <gguf> --info : print bos/eos/add_bos and special ids
#include "llama.h"
#include <dirent.h>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <cstdio>
int main(int argc, char** argv) {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 1;
    const llama_vocab* v = llama_model_get_vocab(m);
    if (std::string(argv[2]) == "--info") {
        printf("n_vocab %d bos %d eos %d eot %d add_bos %d add_eos %d\n", llama_vocab_n_tokens(v), llama_vocab_bos(v), llama_vocab_eos(v), llama_vocab_eot(v), llama_vocab_get_add_bos(v), llama_vocab_get_add_eos(v));
        for (int i = 0; i < llama_vocab_n_tokens(v); i++) if (llama_vocab_is_eog(v, i)) printf("eog %d %s\n", i, llama_vocab_get_text(v, i));
        return 0;
    }
    std::vector<std::string> names;
    DIR* d = opendir(argv[2]);
    while (auto* e = readdir(d)) { std::string n = e->d_name; if (n.size() > 4 && n.substr(n.size()-4) == ".txt") names.push_back(n.substr(0, n.size()-4)); }
    std::sort(names.begin(), names.end());
    for (auto& n : names) {
        std::ifstream in(std::string(argv[2]) + "/" + n + ".txt", std::ios::binary);
        std::stringstream ss; ss << in.rdbuf(); std::string t = ss.str();
        for (int ps = 0; ps < 2; ps++) {
            std::vector<llama_token> toks(t.size() + 16);
            int k = llama_tokenize(v, t.data(), t.size(), toks.data(), toks.size(), true, ps);
            if (k < 0) { toks.resize(-k); k = llama_tokenize(v, t.data(), t.size(), toks.data(), toks.size(), true, ps); }
            printf("%s\t%d\t1\t", n.c_str(), ps);
            for (int i = 0; i < k; i++) printf(i ? " %d" : "%d", toks[i]);
            printf("\n");
        }
    }
}
