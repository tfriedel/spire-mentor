// Each token has a relative byte offset and a 14-bit mask, followed by packed
// 16-word blocks. The last block is padded to the same width for the GPU reader.
#[cfg(not(target_endian = "little"))]
compile_error!("sparse packets require a little-endian host");
fn words(values: &[u16]) -> &[u8] {
    // The view borrows the original slice. All bytes of a u16 are initialized.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}
fn push_direct(dst: &mut Vec<u8>, row: &PolicyRow, packed: &[u8]) {
    let header = [
        row.sec.len(),
        row.cls_kind.len(),
        row.pool_vid.len(),
        packed.len(),
        usize::from(row.is_combat),
        0,
    ];
    for field in header {
        dst.extend_from_slice(&u32::try_from(field).unwrap().to_le_bytes());
    }
    dst.extend_from_slice(&row.sec);
    dst.extend_from_slice(&row.tok_flags);
    for value in &row.cat {
        dst.extend_from_slice(&value.to_le_bytes());
    }
    dst.extend_from_slice(packed);
    dst.extend_from_slice(words(&row.cls_tok));
    dst.extend_from_slice(&row.cls_kind);
    for section in [&row.pool_tok, &row.pool_vid, &row.pool_w] {
        dst.extend_from_slice(words(section));
    }
}
