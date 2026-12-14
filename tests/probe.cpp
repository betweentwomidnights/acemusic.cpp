#include "gguf_model.h"
#include "ggml-alloc.h"
#include <fstream>
#include <vector>

// Exercise the same backend and tensor storage used by inference, one stage at a time.
int main(int argc, char **argv) try {
    if (argc != 4) throw std::runtime_error("usage: acemusic-probe model.gguf tensor output.f32");
    auto model = acemusic::detail::load_gguf_raw(argv[1]);
    auto w = model.get(argv[2]);
    if (ggml_n_dims(w) != 2) throw std::runtime_error("expected a matrix");
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(
        ggml_init({4*1024*1024,nullptr,true}),ggml_free);
    if (!ctx) throw std::runtime_error("graph initialization failed");
    auto g = ggml_new_graph(ctx.get());
    auto x = ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,w->ne[0],1);
    ggml_set_input(x);
    auto y = ggml_mul_mat(ctx.get(),w,x);
    ggml_build_forward_expand(g,y);
    auto backend = model.backend();
    std::unique_ptr<ggml_gallocr,decltype(&ggml_gallocr_free)> alloc(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)),ggml_gallocr_free);
    if (!ggml_gallocr_alloc_graph(alloc.get(),g)) throw std::runtime_error("allocation failed");
    std::vector<float> data(w->ne[0]);
    for (size_t i=0;i<data.size();++i) data[i]=(int(i%17)-8)/8.f;
    ggml_backend_tensor_set(x,data.data(),0,ggml_nbytes(x));
    if (ggml_backend_graph_compute(backend,g)!=GGML_STATUS_SUCCESS)
        throw std::runtime_error("compute failed");
    data.resize(w->ne[1]);
    ggml_backend_tensor_get(y,data.data(),0,ggml_nbytes(y));
    std::ofstream out(argv[3],std::ios::binary);
    out.write(reinterpret_cast<char*>(data.data()),ggml_nbytes(y));
    out.close();
    if (!out) throw std::runtime_error("cannot write projection");
    printf("%s loaded %zu tensors\n",model.string("acemusic.stage").c_str(),model.tensor_names().size());
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
