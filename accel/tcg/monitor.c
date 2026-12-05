/*
 * SPDX-License-Identifier: LGPL-2.1-or-later
 *
 *  QEMU TCG monitor
 *
 *  Copyright (c) 2003-2005 Fabrice Bellard
 */

#include "qemu/osdep.h"
#include "qapi/error.h"
#include "qapi/type-helpers.h"
#include "qapi/qapi-commands-machine.h"
#include "monitor/monitor.h"
#include "monitor/hmp.h"
#include "system/tcg.h"
#include "tcg/tcg.h"
#include "exec/lemu-aot.h"
#include "exec/lemu-native.h"
#include "internal-common.h"

HumanReadableText *qmp_x_query_jit(Error **errp)
{
    g_autoptr(GString) buf = g_string_new("");

    if (!tcg_enabled()) {
        error_setg(errp, "JIT information is only available with accel=tcg");
        return NULL;
    }

    tcg_dump_stats(buf);

    return human_readable_text_from_str(buf);
}

HumanReadableText *qmp_query_lemu_aot(Error **errp)
{
    g_autoptr(GString) buf = g_string_new("");
    LemuAotStats st;
    static const char *const mode_names[] = { "off", "load", "record", "hybrid" };

    if (!tcg_enabled()) {
        error_setg(errp, "LEMU AOT is only available with accel=tcg");
        return NULL;
    }

    lemu_aot_get_stats(&st);
    uint64_t total = st.hits + st.misses;
    double rate = total ? (100.0 * (double)st.hits / (double)total) : 0.0;
    const char *m = (st.mode <= LEMU_AOT_MODE_HYBRID) ? mode_names[st.mode] : "unknown";

    g_string_append_printf(buf,
        "lemu_version: " LEMU_VERSION "\n"
        "mode: %s\n"
        "cache: %s\n"
        "loaded_tbs: %u\n"
        "hits: %" PRIu64 "\n"
        "misses: %" PRIu64 "\n"
        "hit_rate: %.2f%%\n"
        "recorded: %" PRIu64 "\n"
        "skipped: %" PRIu64 "\n"
        "reloc_fail: %" PRIu64 "\n",
        m, st.cache_path[0] ? st.cache_path : "(none)",
        st.loaded_entries, st.hits, st.misses, rate,
        st.recorded, st.skipped, st.reloc_fail);

    {
        LemuNativeStats nst;
        lemu_native_get_stats(&nst);
        g_string_append_printf(buf,
            "native_enabled: %s\n"
            "native_so: %s\n"
            "native_blocks: %u\n"
            "native_hits: %" PRIu64 "\n"
            "native_fallbacks: %" PRIu64 "\n",
            nst.enabled ? "yes" : "no",
            nst.so_path[0] ? nst.so_path : "(none)",
            nst.loaded_blocks, nst.hits, nst.fallbacks);
    }

    return human_readable_text_from_str(buf);
}

HumanReadableText *qmp_lemu_aot_flush(Error **errp)
{
    g_autoptr(GString) buf = g_string_new("");
    LemuAotStats st;

    if (!tcg_enabled()) {
        error_setg(errp, "LEMU AOT is only available with accel=tcg");
        return NULL;
    }

    if (!lemu_aot_flush()) {
        error_setg(errp, "Failed to flush LEMU AOT cache to disk");
        return NULL;
    }

    lemu_aot_get_stats(&st);
    g_string_append_printf(buf,
        "flushed %" PRIu64 " recorded TBs to %s\n",
        st.recorded, st.cache_path[0] ? st.cache_path : "(none)");

    return human_readable_text_from_str(buf);
}

#ifdef CONFIG_HMP
static void hmp_tcg_register(void)
{
    monitor_register_hmp_info_hrt("jit", qmp_x_query_jit);
    monitor_register_hmp_info_hrt("lemu-aot", qmp_query_lemu_aot);
}

type_init(hmp_tcg_register);
#endif
