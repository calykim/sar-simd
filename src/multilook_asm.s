# multilook_asm.s
# void multilook_asm(const float *in, float *out, unsigned W, unsigned H);
#
# 4x4 multi-look in x86-64 SSE. Each output pixel is the average of
# re*re + im*im over a 4x4 block, which is the same as the sum of the squares
# of all 32 floats in the block / 16. So the interleaved data is squared and
# summed directly, with no shuffles to split re and im.
#
# Register use (System V AMD64 calling convention):
#   rdi = in     (const float *)      r12 = W            r8  = oy (output row)
#   rsi = out    (float *)            r13 = OH = H/4     r9  = ox (output col)
#   edx = W                           r14 = OW = W/4     rbx = running row ptr
#   ecx = H                           r15 = row stride   rax,r10,ecx = scratch
#                                            in bytes (W*8)
# DS (downsample factor) is fixed at 4 in each direction.

.intel_syntax noprefix
.text
.globl multilook_asm
.type multilook_asm, @function

multilook_asm:
    push rbx                      # save the callee-saved registers we use
    push r12
    push r13
    push r14
    push r15

    mov   eax, edx                # zero-extend W into a 64-bit register
    mov   r12, rax                #   r12 = W
    mov   eax, ecx                # zero-extend H
    mov   r13, rax                #   r13 = H
    shr   r13, 2                  #   r13 = OH = H / 4   (output rows)
    mov   r14, r12
    shr   r14, 2                  #   r14 = OW = W / 4   (output cols)
    lea   r15, [r12*8]            # r15 = bytes per input row = W * 8
                                  #   (2 floats per pixel * 4 bytes = 8 bytes)

    movss xmm7, dword ptr [rip+inv16]   # xmm7 low lane = 1/16 (the block average)

    xor   r8, r8                  # oy = 0
.Loy:
    cmp   r8, r13                 # while oy < OH
    jae   .Ldone
    xor   r9, r9                  # ox = 0
.Lox:
    cmp   r9, r14                 # while ox < OW
    jae   .Loy_next

    # Byte address of the block's top-left sample:
    #   in + oy*(4 input rows)*stride + ox*(4 complex pixels)*8 bytes
    mov   rax, r8
    imul  rax, r15                # oy * stride
    shl   rax, 2                  #   * 4  (4 input rows make one output row)
    mov   r10, r9
    shl   r10, 5                  # ox * 32 bytes (4 pixels * 8 bytes)
    add   rax, r10
    add   rax, rdi                # rax = &in[block top-left]

    # 4 rows of 8 floats, fully unrolled. Two accumulators so the adds
    # aren't one long dependency chain (my first version used one and was
    # slower than the compiler).
    # xmm0 = left 4 floats of each row, xmm3 = right 4 floats.

    movups xmm0, [rax]           # row 0, left half
    mulps  xmm0, xmm0
    movups xmm3, [rax+16]        # row 0, right half
    mulps  xmm3, xmm3

    movups xmm1, [rax+r15]       # row 1
    mulps  xmm1, xmm1
    addps  xmm0, xmm1
    movups xmm2, [rax+r15+16]
    mulps  xmm2, xmm2
    addps  xmm3, xmm2

    movups xmm1, [rax+r15*2]     # row 2
    mulps  xmm1, xmm1
    addps  xmm0, xmm1
    movups xmm2, [rax+r15*2+16]
    mulps  xmm2, xmm2
    addps  xmm3, xmm2

    lea    rbx, [rax+r15*2]      # row 3 is at base + 3*stride
    add    rbx, r15
    movups xmm1, [rbx]
    mulps  xmm1, xmm1
    addps  xmm0, xmm1
    movups xmm2, [rbx+16]
    mulps  xmm2, xmm2
    addps  xmm3, xmm2

    addps  xmm0, xmm3            # merge the two accumulator chains
    haddps xmm0, xmm0            # fold the 4 lanes down to one total...
    haddps xmm0, xmm0            #   (only one reduction per output pixel)
    mulss  xmm0, xmm7            # multiply the block sum by 1/16 -> average

    mov    rax, r8
    imul   rax, r14              # oy * OW
    add    rax, r9              #   + ox   = output index
    movss  [rsi + rax*4], xmm0   # store the output pixel

    inc    r9
    jmp    .Lox
.Loy_next:
    inc    r8
    jmp    .Loy
.Ldone:
    pop r15                      # restore callee-saved registers
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

.section .rodata
.align 4
inv16:
    .float 0.0625                # 1.0 / 16.0

# Mark the stack as non-executable (silences the linker warning).
.section .note.GNU-stack,"",@progbits
