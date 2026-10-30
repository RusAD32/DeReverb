.text
.global acon_temporal_hook
.hidden acon_temporal_hook
.type acon_temporal_hook,@function
acon_temporal_hook:
    /* Original spectral function retains its frame pointer. Current queued
       neural removal mask is the 24-byte Signal at rbp-0x90, before shaping. */
    lea -0x90(%rbp), %rcx
    jmp acon_temporal_ablation
.size acon_temporal_hook, .-acon_temporal_hook
.section .note.GNU-stack,"",@progbits
