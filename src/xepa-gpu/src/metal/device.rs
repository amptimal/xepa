use core::ptr::NonNull;
use std::ffi::{CStr, c_char, c_void};
type Handle = *mut c_void;
unsafe extern "C" {
    fn xepa_metal_open(source: *const u8, n: usize) -> Handle;
    fn xepa_metal_alloc(ptr: Handle, n: usize) -> Handle;
    fn xepa_metal_run(ptr: Handle, jobs: *const Launch, n: usize) -> i32;
    fn xepa_metal_free(ptr: Handle);
}
#[repr(C)]
pub(super) struct Launch {
    name: *const c_char,
    threads: u32,
    count: u32,
    slots: [u32; 16],
    params: [u32; 8],
}
impl Launch {
    pub fn new(name: &'static CStr, n: usize, slots: &[u32], params: &[u32]) -> Self {
        let mut s = Self {
            name: name.as_ptr(),
            threads: n.try_into().unwrap(),
            count: slots.len() as u32,
            slots: [0; 16],
            params: [0; 8],
        };
        s.slots[..slots.len()].copy_from_slice(slots);
        s.params[..params.len()].copy_from_slice(params);
        s
    }
}
pub(super) struct Session {
    ptr: NonNull<c_void>,
    buffers: Vec<(NonNull<c_void>, usize)>,
    bytes: usize,
}
impl Drop for Session {
    fn drop(&mut self) {
        unsafe { xepa_metal_free(self.ptr.as_ptr()) }
    }
}
impl Session {
    pub fn new() -> Option<Self> {
        let code = concat!(
            include_str!("kernels.metal"),
            "\n",
            include_str!("precise.metal")
        );
        let ptr = NonNull::new(unsafe { xepa_metal_open(code.as_ptr(), code.len()) })?;
        Some(Self {
            ptr,
            buffers: vec![],
            bytes: 0,
        })
    }
    pub fn alloc(&mut self, n: usize) -> Option<u32> {
        let bytes = n.max(1).checked_mul(4)?;
        self.bytes = self.bytes.checked_add(bytes)?;
        if self.bytes > 34_359_738_368 {
            return None;
        }
        let slot = self.buffers.len() as u32;
        let p = NonNull::new(unsafe { xepa_metal_alloc(self.ptr.as_ptr(), bytes) })?;
        self.buffers.push((p, n));
        Some(slot)
    }
    pub fn f(&mut self, v: &[f32]) -> Option<u32> {
        let i = self.alloc(v.len())?;
        self.write(i, v);
        Some(i)
    }
    /// Reserve a second word per value for later promotion. The first
    /// dispatches use a compact, contiguous prefix of the same allocation.
    pub fn staged(&mut self, values: &[f32], words: usize) -> Option<u32> {
        let slot = self.alloc(values.len().checked_mul(words)?)?;
        self.mutable(slot)[..values.len()].copy_from_slice(values);
        Some(slot)
    }
    fn mutable(&mut self, i: u32) -> &mut [f32] {
        let (p, n) = self.buffers[i as usize];
        // All submitted commands have drained and the session is exclusive.
        unsafe { std::slice::from_raw_parts_mut(p.cast().as_ptr(), n) }
    }
    pub fn pairs(&mut self, slot: u32) -> &mut [[f32; 2]] {
        let (pairs, remainder) = self.mutable(slot).as_chunks_mut();
        assert!(remainder.is_empty());
        pairs
    }
    pub fn copy(&mut self, src: u32, dst: u32) {
        let (p, n) = self.buffers[src as usize];
        let (q, m) = self.buffers[dst as usize];
        assert_eq!(n, m);
        assert_ne!(src, dst);
        // Distinct live MTLBuffers, with no outstanding device or host borrows.
        unsafe { std::ptr::copy_nonoverlapping(p.cast::<f32>().as_ptr(), q.cast().as_ptr(), n) }
    }
    pub fn indices(&mut self, v: &[usize]) -> Option<u32> {
        let i = self.alloc(v.len())?;
        let b = self.buffers[i as usize].0;
        let out = unsafe { std::slice::from_raw_parts_mut(b.cast::<u32>().as_ptr(), v.len()) };
        for (t, &x) in out.iter_mut().zip(v) {
            *t = x.try_into().ok()?
        }
        Some(i)
    }
    pub fn read(&self, i: u32) -> &[f32] {
        let (p, n) = self.buffers[i as usize];
        // Buffers are retained until drop. run and write require exclusive access.
        unsafe { std::slice::from_raw_parts(p.cast().as_ptr(), n) }
    }
    pub fn write(&mut self, i: u32, v: &[f32]) {
        let (p, n) = self.buffers[i as usize];
        assert_eq!(n, v.len());
        unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p.cast().as_ptr(), n) }
    }
    pub fn run(&mut self, j: &[Launch]) -> Option<()> {
        for q in j {
            assert!(
                q.threads > 0
                    && q.slots[..q.count as usize]
                        .iter()
                        .all(|&i| (i as usize) < self.buffers.len())
            );
        }
        (unsafe { xepa_metal_run(self.ptr.as_ptr(), j.as_ptr(), j.len()) } != 0).then_some(())
    }
}
