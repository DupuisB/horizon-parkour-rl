//! Small Windows handle query behind a safe API. The client forbids unsafe code.
#![cfg(windows)]
use std::{fs::File, io, mem::MaybeUninit, os::windows::io::AsRawHandle};
use windows_sys::Win32::Storage::FileSystem::{
    BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
};

pub fn link_count(file: &File) -> io::Result<u32> {
    let mut info = MaybeUninit::<BY_HANDLE_FILE_INFORMATION>::uninit();
    // SAFETY: File owns a live handle for the call; the API initializes info
    // on success. No ownership is transferred and the pointer cannot escape.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), info.as_mut_ptr()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { info.assume_init() }.nNumberOfLinks)
}
