/* Adapted from cafenap's docs/source/_static/datatables/init.js,
 * same authors, with the element ids renamed for this project. */
// Initialise DataTables on the dnndatasets model overview table and
// wire the filter panel above it. Safe-noop on pages without the
// table.
//
// Categorical filters drive DataTables column().search() with a
// regex of the selected values; categorical_multi (the Task
// column) uses an alternation regex so a row that contains any of
// the selected tasks matches. Numeric filters register a global
// search function on DataTable.ext.search that compares parsed
// row values against the min / max inputs.

(function () {
    "use strict";

    function escapeRegex(value) {
        return value.replace(/[-/\\^$*+?.()|[\]{}]/g, "\\$&");
    }

    function getSelectedValues(selectEl) {
        return Array.from(selectEl.selectedOptions).map(
            function (opt) { return opt.value; }
        );
    }

    function buildCategoricalRegex(values, mode) {
        if (!values || values.length === 0) {
            return "";
        }
        var escaped = values.map(escapeRegex);
        if (mode === "single") {
            return "^(" + escaped.join("|") + ")$";
        }
        // Multi: match a substring against any selected value
        // (rows whose cell contains the value somewhere).
        return "(" + escaped.join("|") + ")";
    }

    function parseNumericInput(input) {
        var value = input.value.trim();
        if (value === "") {
            return null;
        }
        var parsed = parseFloat(value);
        return Number.isFinite(parsed) ? parsed : null;
    }

    function parseRowValue(raw) {
        if (raw === null || raw === undefined) {
            return null;
        }
        var text = String(raw).trim();
        if (text === "" || text.toLowerCase() === "none") {
            return null;
        }
        var parsed = parseFloat(text);
        return Number.isFinite(parsed) ? parsed : null;
    }

    function attachNumericFilter(api, columnIndex, minInput, maxInput) {
        // Use a closure-captured filter; pushed once globally and
        // re-evaluated whenever .draw() is called.
        var filter = function (settings, rowData) {
            if (settings.nTable !== api.table().node()) {
                return true;
            }
            var min = parseNumericInput(minInput);
            var max = parseNumericInput(maxInput);
            if (min === null && max === null) {
                return true;
            }
            var rowValue = parseRowValue(rowData[columnIndex]);
            if (rowValue === null) {
                return false;
            }
            if (min !== null && rowValue < min) {
                return false;
            }
            if (max !== null && rowValue > max) {
                return false;
            }
            return true;
        };
        DataTable.ext.search.push(filter);
        var onInput = function () { api.draw(); };
        minInput.addEventListener("input", onInput);
        maxInput.addEventListener("input", onInput);
    }

    function wireCategoricalFilter(api, columnIndex, selectEl, mode) {
        selectEl.addEventListener("change", function () {
            var values = getSelectedValues(selectEl);
            var regex = buildCategoricalRegex(values, mode);
            api.column(columnIndex).search(regex, true, false).draw();
        });
    }

    function wireResetButton(panel, api) {
        var resetBtn = panel.querySelector(".dnndatasets-filter-reset");
        if (!resetBtn) {
            return;
        }
        resetBtn.addEventListener("click", function () {
            panel.querySelectorAll("select").forEach(function (s) {
                Array.from(s.options).forEach(function (o) {
                    o.selected = false;
                });
            });
            panel.querySelectorAll("input[type='number']").forEach(
                function (i) { i.value = ""; }
            );
            api.columns().every(function () {
                this.search("");
            });
            api.search("").draw();
        });
    }

    function readColumnMetadata() {
        var script = document.getElementById("dnndatasets-columns");
        if (!script) {
            return [];
        }
        try {
            return JSON.parse(script.textContent);
        } catch (e) {
            return [];
        }
    }

    document.addEventListener("DOMContentLoaded", function () {
        var table = document.getElementById("dnndatasets-table");
        if (!table) {
            return;
        }

        var api = new DataTable(table, {
            paging: true,
            pageLength: 25,
            lengthMenu: [10, 25, 50, 100, -1],
            searching: true,
            ordering: true,
            info: true,
            autoWidth: false,
            order: [[0, "asc"]],
            columnDefs: [
                { targets: "_all", className: "dt-left" }
            ]
        });

        var columns = readColumnMetadata();
        var panel = document.getElementById("dnndatasets-filters");
        if (!panel) {
            return;
        }

        columns.forEach(function (column) {
            if (!column.filterable) {
                return;
            }
            if (
                column.filter_kind === "categorical"
                || column.filter_kind === "categorical_multi"
            ) {
                var selectEl = document.getElementById(
                    "filter-" + column.key
                );
                if (!selectEl) {
                    return;
                }
                var mode = (
                    column.filter_kind === "categorical_multi"
                        ? "multi"
                        : "single"
                );
                wireCategoricalFilter(
                    api, column.index, selectEl, mode
                );
            } else if (column.filter_kind === "numeric") {
                var minInput = panel.querySelector(
                    "input[data-numeric-bound='min']"
                    + "[data-column-key='" + column.key + "']"
                );
                var maxInput = panel.querySelector(
                    "input[data-numeric-bound='max']"
                    + "[data-column-key='" + column.key + "']"
                );
                if (minInput && maxInput) {
                    attachNumericFilter(
                        api, column.index, minInput, maxInput
                    );
                }
            }
        });

        wireResetButton(panel, api);
    });
})();
