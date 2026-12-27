# Checking the raw bytes of older headers

The first K2d scan found a header ending two bytes off an FP32 element
boundary in Swin-T. Nine files have this property. Preserve the initial
reader. Compare raw bytes against a byte view of the loaded parameter,
never taking an FP32 view of potentially unaligned file bytes. Keep the
full-file residue modulo sixteen as physical metadata, but **exclude**
a raw position that fails element alignment from any comparison with a
GPU vectorization condition. Keep the actual CPU state-dict and assignment
addresses separate from physical file positions. Restart both scans.
