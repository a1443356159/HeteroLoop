"""Reproduce the thin patch without modifying the inspected fork."""
import difflib
import pathlib
import argparse

root = pathlib.Path(__file__).resolve().parents[1]
parts = []
for name, destination in (("llama-heteroloop.h", "include/llama-heteroloop.h"), ("llama-heteroloop.cpp", "src/llama-heteroloop.cpp"), ("heteroloop-ouro.cpp", "src/models/heteroloop-ouro.cpp")):
    lines = (root / "patches" / "bridge" / name).read_text(encoding="utf-8").splitlines(keepends=True)
    parts.append(f"diff --git a/{destination} b/{destination}\nnew file mode 100644\n")
    parts.extend(difflib.unified_diff([], lines, fromfile="/dev/null", tofile="b/" + destination))
parser = argparse.ArgumentParser()
parser.add_argument("--reference", type=pathlib.Path, default=root.parent / "loop-ar-edge/third_party/llama.cpp")
args = parser.parse_args()
def change(path, replacements):
    baseline = (args.reference / path).read_text(encoding="utf-8")
    updated = baseline
    for old, new in replacements:
        assert updated.count(old) == 1, (path, old)
        updated = updated.replace(old, new)
    parts.append(f'diff --git a/{path} b/{path}\n')
    parts.extend(difflib.unified_diff(baseline.splitlines(True), updated.splitlines(True), fromfile='a/' + path, tofile='b/' + path, n=3))

change('src/llama-arch.h', [('    LLM_ARCH_ARLOOP,', '    LLM_ARCH_EDGE_OURO,\n    LLM_ARCH_ARLOOP,')])
change('src/llama-arch.cpp', [
    ('    { LLM_ARCH_ARLOOP,', '    { LLM_ARCH_EDGE_OURO, "edge_ouro" },\n    { LLM_ARCH_ARLOOP,'),
    ('        case LLM_ARCH_ARLOOP:\n            return false;', '        case LLM_ARCH_EDGE_OURO:\n        case LLM_ARCH_ARLOOP:\n            return false;')])
change('src/llama-model.cpp', [
    ('        case LLM_ARCH_ARLOOP:\n            return new llama_model_arloop(params);', '        case LLM_ARCH_EDGE_OURO:\n            return new llama_model_hl_ouro(params);\n        case LLM_ARCH_ARLOOP:\n            return new llama_model_arloop(params);'),
    ('            return LLAMA_ROPE_TYPE_NEOX;', '        case LLM_ARCH_EDGE_OURO:\n            return LLAMA_ROPE_TYPE_NEOX;')])
change('src/llama-context.cpp', [('    } else if (model.arch == LLM_ARCH_ARLOOP ||', '    } else if (model.arch == LLM_ARCH_EDGE_OURO || model.arch == LLM_ARCH_ARLOOP ||')])
declaration = '''struct llama_model_hl_ouro : public llama_model_base {
    llama_model_hl_ouro(const llama_model_params & p):llama_model_base(p) {}
    void load_arch_hparams(llama_model_loader & ml) override;
    void load_arch_tensors(llama_model_loader & ml) override;
    struct graph : public llm_graph_context { graph(const llm_graph_params &); };
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params &) const override;
};

'''
change('src/models/models.h', [('struct llama_model_olmo2 :', declaration + 'struct llama_model_olmo2 :')])
# Add target_sources after the target is created, adjacent to a stable include directive.
anchor = 'target_include_directories(llama PUBLIC ../include)\n'
change('src/CMakeLists.txt', [(anchor, anchor + 'target_sources(llama PRIVATE llama-heteroloop.cpp ../include/llama-heteroloop.h)\n')])
(root / "patches" / "llama_cpp_heteroloop.patch").write_text("".join(parts), encoding="utf-8", newline="\n")
print(f"Patch: {sum(len(p.splitlines()) for p in parts)} lines")
