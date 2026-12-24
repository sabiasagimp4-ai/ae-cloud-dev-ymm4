# hatching_ffi

Stable C ABI for Sa_hatching outside After Effects. It calls the same
`effect.rs` renderer as `hatching_plugin` and `hatching_preview`.

```c
uint32_t onmk_abi_version(void);
size_t onmk_hatching_param_count(void);
int32_t onmk_hatching_process(
    const uint8_t *in_ptr, int32_t in_stride,
    uint8_t *out_ptr, int32_t out_stride,
    int32_t width, int32_t height, int32_t format,
    const double *params, size_t params_len);
```

ABI version is 1 and the parameter count is 4. Slots use the AE parameter order:

| Slot | Parameter | Units / range | Default |
|---|---|---|---|
| 0 | Scale | 0.25–8 | 1 |
| 1 | Misregistration | 0–8 px | 0 |
| 2 | Seed | −100000–100000 | 0 |
| 3 | Mode | 1 = Ink, 2 = Colour Print | 1 |

Missing parameter slots take renderer defaults; extra slots are ignored. Format 0
is premultiplied BGRA8 and format 1 is premultiplied RGBA32F. Strides are in
bytes and may include padding. Input and output may be the same buffer. The
wrapper converts to and from the core's straight RGBA float image while keeping
alpha unchanged after the core's finite/clamped alpha handling.

```sh
cargo test --release -p hatching_ffi
cargo xwin build --release --target x86_64-pc-windows-msvc --xwin-arch x86_64 -p hatching_ffi
```
