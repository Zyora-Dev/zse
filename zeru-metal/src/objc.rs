//! Minimal Objective-C runtime bindings.
//!
//! Metal is an Objective-C API, so reaching it means calling objc_msgSend.
//! The `objc`/`metal` crates would do this for us, but the project owns its
//! stack, and the surface we actually need is about twenty selectors.
//!
//! Safety model: every function here is unsafe because it crosses into a
//! dynamically typed runtime. The typed wrappers in `device.rs` are the
//! layer that makes the guarantees.

use core::ffi::{c_char, c_void};

pub type Id = *mut c_void;
pub type Sel = *const c_void;
pub type Class = *mut c_void;

pub const NIL: Id = core::ptr::null_mut();

#[link(name = "objc", kind = "dylib")]
extern "C" {
    pub fn objc_getClass(name: *const c_char) -> Class;
    pub fn sel_registerName(name: *const c_char) -> Sel;
    pub fn objc_msgSend();
}

/// Look up a selector from a NUL-terminated byte string.
///
/// # Safety
/// `name` must be NUL-terminated.
pub unsafe fn sel(name: &[u8]) -> Sel {
    debug_assert_eq!(name.last(), Some(&0), "selector must be NUL-terminated");
    // SAFETY: caller guarantees NUL termination.
    unsafe { sel_registerName(name.as_ptr() as *const c_char) }
}

/// Look up a class by name.
///
/// # Safety
/// `name` must be NUL-terminated.
pub unsafe fn class(name: &[u8]) -> Class {
    debug_assert_eq!(name.last(), Some(&0), "class name must be NUL-terminated");
    // SAFETY: caller guarantees NUL termination.
    unsafe { objc_getClass(name.as_ptr() as *const c_char) }
}

/// Typed msgSend wrappers.
///
/// objc_msgSend's real signature depends on the method being called, so it
/// must be transmuted to the right one at each call site. Getting this wrong
/// is undefined behaviour, which is why these are centralised here rather
/// than written inline.
macro_rules! msg_send {
    ($ret:ty $(, $arg:ty)*) => {{
        // SAFETY: the caller asserts this signature matches the selector.
        core::mem::transmute::<
            unsafe extern "C" fn(),
            unsafe extern "C" fn(Id, Sel $(, $arg)*) -> $ret,
        >(objc_msgSend)
    }};
}

/// `[obj sel]` returning an object pointer.
///
/// # Safety
/// `sel` must name a zero-argument method on `obj` returning an object.
pub unsafe fn send0(obj: Id, s: Sel) -> Id {
    // SAFETY: signature asserted by caller.
    unsafe { msg_send!(Id)(obj, s) }
}

/// `[obj sel:a]` returning an object pointer.
///
/// # Safety
/// `sel` must name a one-argument method taking a pointer-sized value.
pub unsafe fn send1(obj: Id, s: Sel, a: *const c_void) -> Id {
    // SAFETY: signature asserted by caller.
    unsafe { msg_send!(Id, *const c_void)(obj, s, a) }
}

/// `[obj sel:a b:b]` returning an object pointer.
///
/// # Safety
/// As above, with two pointer-sized arguments.
pub unsafe fn send2(obj: Id, s: Sel, a: *const c_void, b: *const c_void) -> Id {
    // SAFETY: signature asserted by caller.
    unsafe { msg_send!(Id, *const c_void, *const c_void)(obj, s, a, b) }
}

/// `[obj sel:a b:b c:c]` returning an object pointer.
///
/// # Safety
/// As above, with three pointer-sized arguments.
pub unsafe fn send3(obj: Id, s: Sel, a: *const c_void, b: *const c_void, c: *const c_void) -> Id {
    // SAFETY: signature asserted by caller.
    unsafe { msg_send!(Id, *const c_void, *const c_void, *const c_void)(obj, s, a, b, c) }
}

/// `[obj sel]` returning usize (for NSUInteger-returning methods).
///
/// # Safety
/// `sel` must name a zero-argument method returning NSUInteger.
pub unsafe fn send0_usize(obj: Id, s: Sel) -> usize {
    // SAFETY: signature asserted by caller.
    unsafe { msg_send!(usize)(obj, s) }
}

/// `[obj sel]` returning bool.
///
/// # Safety
/// `sel` must name a zero-argument method returning BOOL.
pub unsafe fn send0_bool(obj: Id, s: Sel) -> bool {
    // SAFETY: signature asserted by caller.
    unsafe { msg_send!(bool)(obj, s) }
}

/// `[obj sel]` with no return value.
///
/// # Safety
/// `sel` must name a zero-argument void method.
pub unsafe fn send0_void(obj: Id, s: Sel) {
    // SAFETY: signature asserted by caller.
    unsafe { msg_send!(())(obj, s) }
}

/// Release an object we own.
///
/// # Safety
/// `obj` must be a valid object we hold a reference to, released once.
pub unsafe fn release(obj: Id) {
    if !obj.is_null() {
        // SAFETY: caller guarantees ownership.
        unsafe { send0_void(obj, sel(b"release\0")) };
    }
}

/// Build an NSString from a Rust &str (UTF-8, no interior NUL).
///
/// # Safety
/// Returns an owned object; caller must release it.
pub unsafe fn nsstring(s: &str) -> Id {
    // SAFETY: NSString class exists in Foundation, which Metal links.
    unsafe {
        let cls = class(b"NSString\0");
        let alloc = send0(cls as Id, sel(b"alloc\0"));
        // initWithBytes:length:encoding: avoids needing a NUL-terminated copy.
        // NSUTF8StringEncoding == 4.
        let f = core::mem::transmute::<
            unsafe extern "C" fn(),
            unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) -> Id,
        >(objc_msgSend);
        f(
            alloc,
            sel(b"initWithBytes:length:encoding:\0"),
            s.as_ptr() as *const c_void,
            s.len(),
            4,
        )
    }
}

/// Read an NSString's UTF-8 bytes into a Rust String. Used for error text.
///
/// # Safety
/// `s` must be a valid NSString or nil.
pub unsafe fn nsstring_to_string(s: Id) -> String {
    if s.is_null() {
        return String::new();
    }
    // SAFETY: UTF8String returns a NUL-terminated C string owned by `s`.
    unsafe {
        let p = send0(s, sel(b"UTF8String\0")) as *const c_char;
        if p.is_null() {
            return String::new();
        }
        let mut len = 0;
        while *p.add(len) != 0 {
            len += 1;
        }
        let bytes = core::slice::from_raw_parts(p as *const u8, len);
        String::from_utf8_lossy(bytes).into_owned()
    }
}
