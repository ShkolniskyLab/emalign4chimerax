from chimerax.core import tools
from chimerax.core.tools import ToolInstance
from chimerax.ui import MainToolWindow
from chimerax.ui.widgets import vertical_layout, button_row, ModelMenuButton, CollapsiblePanel, EntriesRow
from Qt.QtWidgets import QFrame, QHBoxLayout, QLabel
from chimerax.map import Volume
from .emalign_cmd import emalign


class EMalignDialog(ToolInstance):
    def __init__(self, session, tool_name):
        ToolInstance.__init__(self, session, tool_name)
        tw = MainToolWindow(self)
        self.tool_window = tw
        parent = tw.ui_area

        layout = vertical_layout(parent, margins=(5, 0, 0, 0))

        self.log = session.logger

        # Make menus to choose maps for alignment:
        mf = self._create_emalign_map_menu(parent)
        layout.addWidget(mf)

        # Align button:
        bf = self._create_action_buttons(parent)
        layout.addWidget(bf)

        # Make optional arguments fields:
        options = self._create_options_gui(parent)
        layout.addWidget(options)

        # Make actions guide:
        guide = self._create_guide(parent)
        layout.addWidget(guide)

        # Status line:
        self._status_label = sl = QLabel(parent)
        layout.addWidget(sl)

        layout.addStretch(1)  # Extra space at end

        tw.manage(placement="side")

    def _create_emalign_map_menu(self, parent):
        mf = QFrame(parent)
        mlayout = QHBoxLayout(mf)
        mlayout.setContentsMargins(0, 0, 0, 0)
        mlayout.setSpacing(10)

        fl = QLabel('Align query map', mf)
        mlayout.addWidget(fl)

        self._query_map_menu = qm = ModelMenuButton(self.session, class_filter=Volume)
        vlist = self.session.models.list(type=Volume)
        if vlist:
            qm.value = vlist[1] if len(vlist) > 1 else vlist[0]
        qm.value_changed.connect(self._object_chosen)
        mlayout.addWidget(qm)

        iml = QLabel('to reference map', mf)
        mlayout.addWidget(iml)

        self._ref_map_menu = rm = ModelMenuButton(self.session, class_filter=Volume)
        mlayout.addWidget(rm)
        if vlist:
            rm.value = vlist[0]

        rm.value_changed.connect(self._object_chosen)

        mlayout.addStretch(1)

        return mf

    def _create_action_buttons(self, parent):
        f, buttons = button_row(parent, [('align', self._emalign),
                                         ('options', self._show_or_hide_options),
                                         ('help', self._show_or_hide_guide)], spacing=10, button_list=True)

        return f

    def _create_guide(self, parent):
        self._guide_panel = g = CollapsiblePanel(parent, title=None)

        return g

    def _show_or_hide_guide(self):
        # self._guide_panel.toggle_panel_display()
        from chimerax.help_viewer import show_url
        show_url(self.session, 'https://cxtoolshed.rbvi.ucsf.edu/apps/chimeraxemalign')

    def _create_options_gui(self, parent):
        self._options_panel = p = CollapsiblePanel(parent, title=None)
        f = p.content_area

        # Create refinement with 'Fit in Map' option:
        use_fit_map = EntriesRow(f, True, 'Refine with Fit in Map')
        self._use_fit_map = use_fit_map.values[0]
        self._use_fit_map_frame = use_fit_map.frame

        # Create option to display detailed log:
        log = EntriesRow(f, False, 'Display detailed log')
        self._display_log = log.values[0]
        self._display_log_frame = log.frame

        self._update_options()

        return p

    def _show_or_hide_options(self):
        self._options_panel.toggle_panel_display()

    def _emalign(self):
        query_map = self._query_map()
        ref_map = self._ref_map()

        if query_map is None:
            self.status('Choose map to align to the reference map.')
            return
        if ref_map is None:
            self.status('Choose map to align the query map to.')
            return
        if query_map == ref_map:
            self.status('The reference map must be different from the query map.')
            return

        emalign(self.session, ref_map, query_map, refine=self._use_fit_map.value,
                show_log=self._display_log.value)

    @classmethod
    def get_singleton(self, session, create=True):
        return tools.get_singleton(session, EMalignDialog, 'EMalign', create=create)

    def status(self, message, log=False):
        self._status_label.setText(message)
        if log:
            self.session.logger.info(message)

    def _object_chosen(self):
        self._update_options()
        self._status_label.setText(' ')

    def _update_options(self):
        ref, query = self._ref_map(), self._query_map()
        have_maps = ref is not None and query is not None
        self._use_fit_map_frame.setEnabled(have_maps)
        self._display_log_frame.setEnabled(have_maps)

    def _ref_map(self):
        m = self._ref_map_menu.value
        return m if isinstance(m, Volume) else None

    # The query map chosen to align to the reference map:
    def _query_map(self):
        m = self._query_map_menu.value
        return m if isinstance(m, Volume) else None


def emalign_dialog(session, create=False):
    return EMalignDialog.get_singleton(session, create=create)


def show_emalign_dialog(session):
    return emalign_dialog(session, create=True)
