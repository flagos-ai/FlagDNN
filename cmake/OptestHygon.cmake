# DTK 26.10 exports an absolute librt.so path even on glibc installations
# that only ship librt.so.1. Fix the imported target in this build only.
function(flagdnn_fix_miopen_rt)
  if(TARGET MIOpen)
    get_target_property(libs MIOpen INTERFACE_LINK_LIBRARIES)
    set(rt "/usr/lib/x86_64-linux-gnu/librt.so")
    if(rt IN_LIST libs AND NOT EXISTS "${rt}" AND EXISTS "${rt}.1")
      list(REMOVE_ITEM libs "${rt}")
      list(APPEND libs "${rt}.1")
      set_property(TARGET MIOpen PROPERTY INTERFACE_LINK_LIBRARIES "${libs}")
    endif()
  endif()
endfunction()
cmake_language(DEFER CALL flagdnn_fix_miopen_rt)
