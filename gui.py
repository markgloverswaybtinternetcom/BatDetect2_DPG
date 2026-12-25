import dearpygui.dearpygui as dpg
import sys, os, subprocess, utils
if sys.platform.startswith("win"): 
    import DearPyGui_DragAndDrop as DragAndDrop
import numpy, soundfile, sounddevice, time, warnings, json, wakepy, json, colorama, datetime
import re, multiprocessing, ctypes, math, torchaudio, torch, torchaudio_filters, traceback, webbrowser, chime
import pandas, polars, argparse
from screeninfo import get_monitors
from SpecDisplay import SpecDisplay
from FileDialog import FileDialog
from Classifier import Classifier
from EchoMeter import EchoMeter

PSD_WIDTH = 80;  SLIDER_W = 17; AMP_HT=80; SCROLL_HT=19; BUTTON_HT=19; STATUS_HT=24; SPACING=7; HEADER=30; COLOR_SCALE_W=55
CONFIG_FILE = "gui_Config.json"; EXAMPLE_FILE = os.path.join("Resources", "bats", "NoctuleFeedingBuzz.wav")
DISPLAY_ROWS=7; ROW_PXL = 17 # table scrolling
TITLE = "Bat Detect GUI"
    
class MainWindow(): 
    """Graphical user interface using DearPyGui"""    
    def __init__(self):
        parser = argparse.ArgumentParser(description='Display and classify bat calls')
        parser.add_argument('-model', '--model', type=str, help='Model to be used for classifying', default='')
        args = parser.parse_args()
        self.model = args.model       
        self.SpeciesNames = pandas.read_csv(os.path.join("Resources", "SpeciesNames.csv"))
        self.lastMousePos = self.LabelStartPlot = self.StatusLabel = self.AssignSpeciesID = self.AssignCallTypeID = None
        self.lastRow = self.FileTableRow = self.FilesDF = self.SoundProcess = self.soundLine = self.lastMousePlotPos = self.calls = None
        self.MultiFile = config["MultiFile"]
        self.refreshAnn = False
        if torch.cuda.is_available(): print(colorama.Fore.GREEN + "torch.cuda.is_available" + colorama.Fore.RESET)
        else: print(colorama.Fore.RED + "torch.cuda is not available" + colorama.Fore.RESET)

        with dpg.window(label=TITLE.replace(" ", ""), width=-1, height=-1, pos=(0, 0), tag=TITLE.replace(" ", "")) as self.mainWindow:
            self.EditMode = config["EditMode"]; 
            self.SpeciesLanguage = config["SpeciesLanguage"] 
            self.CallTypes = ("Echolocation", "Social", "Feeding Buzz")
            self.Range = float(config["Range"]);
            self.SpecDisplay3 = SpecDisplay(self.mainWindow, config, parentSelf=self, activeButtonCallback=self.activeButton3, showDisplay=False, showAmp=False)
            self.SpecDisplay2 = SpecDisplay(self.mainWindow, config, parentSelf=self, activeButtonCallback=self.activeButton2, showDisplay=False, showAmp=False)
            self.ActiveDisplay = self.SpecDisplay1 = SpecDisplay(self.mainWindow, config, parentSelf=self, activeButtonCallback=self.activeButton1)                   
            self.FileDialog = FileDialog(self.FileDialog_Finished)
            with dpg.group(horizontal=True, height=BUTTON_HT * config["scale"]):               
                SelectFileButton = dpg.add_button(label="Open Dir/File ...", height=-1, callback=self.FileDialog.Show)
                self.RangeCombo = dpg.add_combo(label="Range", items=("0.25s", "0.5s", "1.0s", "2.0s", "5.0s", "10s", "15s"), 
                    width=60*config["scale"], default_value=f"{self.SpecDisplay1.Range}s", callback=self.RangeListbox_changed)
                self.LowFilterCombo = dpg.add_combo(label="Low Filter", 
                    items=("> 0 kHz", "> 5 kHz", "> 10 kHz", "> 15 kHz", "> 20 kHz", "> 25 kHz", "> 30 kHz", "> 35 kHz", "> 40 kHz", "> 50 kHz", "> 60 kHz", "> 70 kHz"), 
                    width=95*config["scale"],  callback=self.LowFilterListBox_changed)
                self.HighFilterCombo = dpg.add_combo(label="High Filter", items=("< 125 kHz", "< 110 kHz", "< 100 kHz", "< 90 kHz", "< 80 kHz", "< 70 kHz", "< 60 kHz", "< 50 kHz", "< 40 kHz"), 
                    width=95*config["scale"], callback=self.HighFilterListBox_changed)
                self.SpeciesLanguageCombo = dpg.add_combo(label="Species Language", items=("Latin","LatinAbbrev", "English", "EnglishAbbrev", "None"),
                    width=115*config["scale"], default_value=self.SpeciesLanguage, callback=self.SpeciesLanguageCombo_changed)
                self.EditCombo = dpg.add_combo(label="Edit", items=("None", "Source", "Train"), width=100*config["scale"], 
                    default_value=self.EditMode, callback=self.EditModeListbox_changed)
                self.AssignSpeciesCombo = dpg.add_combo(label="Assign Species", width=180 * config["scale"], callback=self.AssignSpeciesCombo_changed)
                self.AssignCallTypeID = 0
                self.AssignCallTypeCombo = dpg.add_combo(label="Call Type", items=self.CallTypes, width=110*config["scale"], 
                    default_value=self.CallTypes[self.AssignCallTypeID], callback=self.AssignCallTypeCombo_changed)
                self.TruncateFileEnd = dpg.add_button(label="Truncate File", show=False, height=-1, callback=self.TruncateFileEnd_click)
                self.DeleteFile = dpg.add_button(label="Delete File", show=False, height=-1, callback=self.DeleteFile_click)
                self.saveMapButton = dpg.add_button(label="Save Map", show=False, height=-1, callback=self.SaveMap_click)
                self.HelpButton = dpg.add_button(label="Help", width=60*config["scale"], callback=self.HelpButton_pressed)                     
            with dpg.table(policy=dpg.mvTable_SizingFixedFit, scrollY=True, height=config["height"] * 0.2) as self.FileTable:
                dpg.add_table_column(label="Filename")
                dpg.add_table_column(label="Bat Calls")

            self.StatusLabel = dpg.add_button(width=-1, height=STATUS_HT * config["scale"])
            sys.excepthook = self.notify_exception
        
        # style for the GUI elements
        BACKGROUND_COLOUR = (0,0,0)
        with dpg.theme() as self.align_right:
            with dpg.theme_component(dpg.mvButton):
                dpg.add_theme_style(dpg.mvStyleVar_ButtonTextAlign, 1.00, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_Button, BACKGROUND_COLOUR, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, BACKGROUND_COLOUR, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, BACKGROUND_COLOUR, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 255 , 255), category=dpg.mvThemeCat_Core)
        with dpg.theme() as self.red_align_right:
            with dpg.theme_component(dpg.mvButton):
                dpg.add_theme_style(dpg.mvStyleVar_ButtonTextAlign, 1.00, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_Button, BACKGROUND_COLOUR, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, BACKGROUND_COLOUR, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, BACKGROUND_COLOUR, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 0 ,0), category=dpg.mvThemeCat_Core)
        with dpg.theme() as self.green_align_right:
            with dpg.theme_component(dpg.mvButton):
                dpg.add_theme_style(dpg.mvStyleVar_ButtonTextAlign, 1.00, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_Button, BACKGROUND_COLOUR, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, BACKGROUND_COLOUR, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, BACKGROUND_COLOUR, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_Text, (0, 255 ,0), category=dpg.mvThemeCat_Core)
        with dpg.theme() as self.yellow_align_right:
            with dpg.theme_component(dpg.mvButton):
                dpg.add_theme_style(dpg.mvStyleVar_ButtonTextAlign, 1.00, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_Button, BACKGROUND_COLOUR, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, BACKGROUND_COLOUR, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, BACKGROUND_COLOUR, category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 255 ,0), category=dpg.mvThemeCat_Core)
        dpg.bind_item_theme(self.StatusLabel, self.align_right)
        with dpg.font_registry():
            default_font = dpg.add_font("./Resources/Swansea-q3pd.ttf", config["font"])
            bold_font = dpg.add_font("./Resources/SwanseaBold-D0ox.ttf", int(config["font"] * 1.5))
        if config["scale"] < 0.8 or config["scale"] > 1.2: 
            print(f"MainWindow default_font altered to Swansea-q3pd.ttf {config['font']=} {config['scale']=}")
            dpg.bind_font(default_font)
        dpg.bind_item_font(self.StatusLabel, bold_font)
        with dpg.theme() as greenButton_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (0, 100, 0, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (0, 125, 0, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (0, 150, 0, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 10, category=dpg.mvThemeCat_Core)
        with dpg.theme() as self.magentaButton_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (119, 0, 119, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (139, 0, 139, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (149, 0, 149, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 10, category=dpg.mvThemeCat_Core)
        with dpg.theme() as self.magentaText_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 0, 255, 255), category=dpg.mvThemeCat_Core)
        with dpg.theme() as orangeText_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Text, (255,165,0, 255), category=dpg.mvThemeCat_Core)
        with dpg.theme() as blueProgress_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_PlotHistogram, (0, 0, 100, 255), category=dpg.mvThemeCat_Core)
        with dpg.theme() as table_theme:
            with dpg.theme_component(dpg.mvTable):
                dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered, (0, 150, 0, 50), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_HeaderActive, (0, 150, 0, 50), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_Header, (0, 0, 0, 0), category=dpg.mvThemeCat_Core)
        # apply style to individual elements
        dpg.bind_item_theme(SelectFileButton, greenButton_theme)
        dpg.bind_item_theme(self.FileTable, table_theme)
        dpg.bind_item_theme(self.saveMapButton, self.magentaButton_theme)
        dpg.bind_item_theme(self.EditCombo, self.magentaText_theme)
        dpg.bind_item_theme(self.AssignSpeciesCombo, self.magentaText_theme)
        dpg.bind_item_theme(self.AssignCallTypeCombo, self.magentaText_theme)
        dpg.bind_item_theme(self.SpeciesLanguageCombo, orangeText_theme)
        dpg.bind_item_theme(self.TruncateFileEnd, self.magentaButton_theme)
        dpg.bind_item_theme(self.DeleteFile, self.magentaButton_theme)
        
        # mouse and keyboard handlers
        with dpg.item_handler_registry(tag="main resize handler") as resize_handler:
            dpg.add_item_resize_handler(callback=self.resize_handler)
        dpg.bind_item_handler_registry(self.mainWindow, "main resize handler")
        with dpg.handler_registry(tag="mouse handler") :
            dpg.add_mouse_release_handler(button=dpg.mvMouseButton_Left, callback=self.zoom_release_handler)
            dpg.add_mouse_drag_handler(button=dpg.mvMouseButton_Left, callback=self.zoom_drag_handler)
            dpg.add_mouse_release_handler(button=dpg.mvMouseButton_Right, callback=self.label_release_handler)
            dpg.add_mouse_drag_handler(button=dpg.mvMouseButton_Right, callback=self.label_drag_handler)
        with dpg.handler_registry(show=True):
            dpg.add_key_press_handler(key=dpg.mvKey_Up, callback=self.UpKey_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_Down, callback=self.DownKey_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_Left, callback=self.LeftKey_pressed)
            dpg.add_key_press_handler(key=dpg.mvKey_Right, callback=self.RightKey_pressed)          

        # Initialise display from last time closed down
        self.classify = Classifier()
        if sys.platform.startswith("win"): DragAndDrop.set_drop(self.FileDrop)
        self.SpecDisplay1.dir = config['dir']; self.SpecDisplay1.file = config['file']
        self.SpeciesLanguageCombo_changed(None, self.SpeciesLanguage, None)
        self.EditModeListbox_changed(None, self.EditMode, None)
        if len(config['echoMeterDir']) > 0:
            self.LoadEchoMeterDir(config['echoMeterDir'])
            matches = self.FilesDF.filter(polars.col("Filename") == config["file"])
            matching_rows = (self.FilesDF.with_row_count("row_nr").filter(polars.col("Filename") == config["file"]).select("row_nr").to_series().to_list())
            if len(matching_rows) > 0:
                row = matching_rows[0]
                dpg.highlight_table_row(self.FileTable, row, color=[0,150,0])
                self.ScrollToRow(row)
                self.lastRow = row
                self.MultiFile = True; self.resize_handler(0, None, None)
                self.Status(f"'{config['echoMeterDir']}' Echo Meter files, select file") 
        elif self.MultiFile and os.path.isdir(self.SpecDisplay1.dir):
            dirResults_file = os.path.join(self.SpecDisplay1.dir, "BatDetect2 Results.csv")
            if os.path.isfile(dirResults_file):
                self.LoadBatDetectTable(self.FileTable, self.SpecDisplay1.dir)
            else:
                self.LoadBtoPipelineResults(self.SpecDisplay1.dir)
            if len(config["file"]) > 0 and self.FilesDF is not None:
                matching_rows = (self.FilesDF.with_row_count("row_nr").filter(polars.col("Filename") == config["file"]).select("row_nr").to_series().to_list())
                print(f"MainWindow {config['file']=}, {matching_rows=}")
                if len(matching_rows) > 0:
                    row = matching_rows[0]
                    try:
                        print(f"MainWindow {config['file']=}, {row=}")
                        dpg.highlight_table_row(self.FileTable, row, color=[0,150,0]) 
                        self.ScrollToRow(row)
                        self.FileTableRow = self.lastRow = row
                        self.MultiFile = True; self.resize_handler(0, None, None)
                        self.Status(f"'{self.SpecDisplay1.dir}' files, select file") 
                    except: print(colorama.Fore.RED + f"MainWindow {row=} not in self.FileTable?" + colorama.Fore.RESET)
        else:
            self.MultiFile = False; self.resize_handler(0, None, None)
            if config['file'] == EXAMPLE_FILE:
                self.HelpButton_pressed()
            self.Status("Drag Drop file or directory onto App, to load it")
        if len(config["file"]) > 0:
            lastFile = os.path.join(config["dir"], config["file"])
            if os.path.isfile(lastFile):
                self.LoadClassifiedFile(lastFile, self.SpecDisplay1, minT=config["minT"])
            else:
                self.Status(f"LAST FILE '{lastFile}' NO LONGER EXISTS", error=True)

    def notify_exception(self, type, value, tb):
        """Make user aware of any exception using sound and GUI status line"""
        traceback_details = "\n".join(traceback.extract_tb(tb).format())
        msg = f"caller: {' '.join(sys.argv)}\n{type}: {value}\n{traceback_details}"
        print(colorama.Fore.RED + msg + colorama.Fore.RESET)
        self.Status("EXCEPTION see console", error=True)

    def FileDialog_Finished(self, f, displayN, nRow, dirList):
        print(f"FileDialog_Finished {f=} {displayN=}")
        # nRow, dirList set by FileDialog in same order as displayed
        self.LoadFileOrDir(f, displayN, nRow, dirList)
        self.SetActiveDisplayN(displayN)
        
    def HelpButton_pressed(self):
        """HTML help page on request or if default configuration"""
        webbrowser.open_new_tab(os.path.join("file:", os.getcwd(), "help.html"))
        
    def ScrollToRow(self, row): 
        """DearPyGUI does not provide a good table function to do this, need to guess pixel movement"""
        y = dpg.get_y_scroll(self.FileTable)
        yMax = dpg.get_y_scroll_max(self.FileTable)
        rowSize = yMax/len(self.FilesDF)
        print(f"ScrollToRow {y=} {yMax=} {row=} {len(self.FilesDF)} {rowSize=}")
        if yMax > 0: pxl = (row +1) * rowSize
        else: pxl = (row +1) * ROW_PXL
        dpg.set_y_scroll(self.FileTable, pxl)

    def resize_handler(self, sender, app_data, user_data):
        """Resize GUI elements in proportion to fill window"""
        config["height"] = dpg.get_viewport_height()
        config["width"] = dpg.get_viewport_width()
        pos = dpg.get_viewport_pos()
        config["x"] = pos[0]
        config["y"] = pos[1]
        print(f"resize_handler {self.MultiFile=} {config['width']=} {config['height']=} {pos=}")
        
        if self.MultiFile: 
            dpg.configure_item(self.FileTable, show=True)
            topHeight = 0.8 * config["height"]
            dpg.configure_item(self.FileTable, height = config["height"] - topHeight)        
        else:
            dpg.configure_item(self.FileTable, show=False)       
            topHeight = config["height"]
        
        if dpg.get_item_configuration(self.SpecDisplay2.topGroup)['show']:
            specHeight = (topHeight - (2*SCROLL_HT + 3*BUTTON_HT + STATUS_HT + HEADER ) * config["scale"] - SPACING *8)//2 
            #print(f"resize_handler 2 displays {specHeight=}")
            dpg.configure_item(self.SpecDisplay1.ampPlot, show=False) 
            dpg.configure_item(self.SpecDisplay2.bottomGroup, show=True)      
            if dpg.get_item_configuration(self.SpecDisplay3.topGroup)['show']:
                specHeight = (topHeight - (3*SCROLL_HT + 4*BUTTON_HT + STATUS_HT + HEADER ) * config["scale"] - SPACING *8)//3 
                dpg.configure_item(self.SpecDisplay1.topGroup, height=specHeight)
                dpg.configure_item(self.SpecDisplay2.topGroup, height=specHeight)
                dpg.configure_item(self.SpecDisplay3.topGroup, height=specHeight)
                dpg.configure_item(self.SpecDisplay3.bottomGroup, show=True)      
            else:
                specHeight = (topHeight - (2*SCROLL_HT + 3*BUTTON_HT + STATUS_HT + HEADER ) * config["scale"] - SPACING *8)//2 
                dpg.configure_item(self.SpecDisplay1.topGroup, height=specHeight)
                dpg.configure_item(self.SpecDisplay2.topGroup, height=specHeight)
        elif dpg.get_item_configuration(self.SpecDisplay1.topGroup)['show']:
                specHeight = topHeight - (AMP_HT + SCROLL_HT + 2*BUTTON_HT + STATUS_HT+ HEADER ) * config["scale"] - SPACING *6
                #print(f"resize_handler 1 display {specHeight=}")
                dpg.configure_item(self.SpecDisplay1.ampPlot, show=True)
                dpg.configure_item(self.SpecDisplay1.topGroup, height=specHeight)  
        
    def UpKey_pressed(self, sender, app_data, user_data):
        """Display previous file in FileTable or directory"""
        print(f"UpKey_pressed {self.MultiFile=} {self.lastRow=} {self.ActiveDisplay.dirIndex=}")
        if self.ActiveDisplay == self.SpecDisplay1 and self.MultiFile:
            print(f"UpKey_pressed TableRow")
            if self.lastRow is None or self.lastRow == 0: row = 0
            else: row = self.lastRow -1
            self.ScrollToRow(row)
            user_data = [self.FileTable,  self.FilesDF, row, row]
            print(f"UpKey_pressed {row +1} ")
            self.TableRow_selected(0, [], user_data)
        elif self.ActiveDisplay.dirIndex > 0:
            self.ActiveDisplay.dirIndex -= 1
            self.LoadClassifiedFile(self.ActiveDisplay.dirFiles[self.ActiveDisplay.dirIndex], self.ActiveDisplay)
        else:
            self.ActiveDisplay.dirIndex = len(self.ActiveDisplay.dirFiles) -1 # wrap arround
            self.LoadClassifiedFile(self.ActiveDisplay.dirFiles[self.ActiveDisplay.dirIndex], self.ActiveDisplay)
                
    def DownKey_pressed(self, sender, app_data, user_data):
        """Display next file in FileTable or directory"""
        print(f"UpKey_pressed {self.MultiFile=} {self.lastRow=} {self.ActiveDisplay.dirIndex=}")
        if self.ActiveDisplay == self.SpecDisplay1 and self.MultiFile:
            print(f"DownKey_pressed TableRow")
            if self.lastRow is None: row = 1
            else: row = self.lastRow +1
            self.ScrollToRow(row)
            if row < len(self.FilesDF):
                user_data = [self.FileTable,  self.FilesDF, row, row]
                print(f"DownKey_pressed {row +1} ")
                self.TableRow_selected(0, [], user_data)      
        elif self.ActiveDisplay.dirIndex < len(self.ActiveDisplay.dirFiles) -1:
            self.ActiveDisplay.dirIndex += 1
            self.LoadClassifiedFile(self.ActiveDisplay.dirFiles[self.ActiveDisplay.dirIndex], self.ActiveDisplay)
        elif len(self.ActiveDisplay.dirFiles) > 0:
            self.ActiveDisplay.dirIndex = 0 # wrap arround
            self.LoadClassifiedFile(self.ActiveDisplay.dirFiles[self.ActiveDisplay.dirIndex], self.ActiveDisplay)
             
    def LeftKey_pressed(self, sender, app_data, user_data):
        """Display previous screenfull of spectrogram and sound in current file"""
        print(f"LeftKey_pressed {self.Range=}")        
        if self.ActiveDisplay.minT - self.Range < 0: self.ActiveDisplay.maxT = self.Range; self.ActiveDisplay.minT = 0
        else: self.ActiveDisplay.minT -= self.Range; self.ActiveDisplay.maxT -= self.Range
        self.ActiveDisplay.DisplaySpectogram()
        if self.FilesDF is not None: self.FileMinTs[self.lastRow] = self.ActiveDisplay.minT
        print(f"LeftKey_pressed {self.ActiveDisplay.minT=}")
        dpg.set_value(self.ActiveDisplay.ScrollBar, self.ActiveDisplay.minT) 

    def RightKey_pressed(self, sender, app_data, user_data):
        """Display next screenfull of spectrogram and sound in current file"""
        if self.ActiveDisplay.maxT + self.Range > self.ActiveDisplay.duration: 
            self.ActiveDisplay.maxT = self.ActiveDisplay.duration
            if self.ActiveDisplay.maxT - self.Range < 0: self.ActiveDisplay.maxT = self.Range; self.ActiveDisplay.minT = 0            
            else: self.ActiveDisplay.minT = self.ActiveDisplay.duration - self.Range
        else: self.ActiveDisplay.minT += self.Range; self.ActiveDisplay.maxT += self.Range
        print(f"RightKey_pressed {self.Range=} {self.ActiveDisplay.duration=} {self.ActiveDisplay.minT=} {self.ActiveDisplay.maxT=}")
        self.ActiveDisplay.DisplaySpectogram()
        print(f"RightKey_pressed {self.lastRow=} {self.ActiveDisplay.minT=}")
        if self.FilesDF is not None: self.FileMinTs[self.lastRow] = self.ActiveDisplay.minT
        dpg.set_value(self.ActiveDisplay.ScrollBar, self.ActiveDisplay.minT) 
    
    def zoom_drag_handler(self, sender, app_data, user_data):
        """Record start of zoom"""
        display = self.WhichDisplay()
        if display is not None and display.ZoomStart is None:
            display.ZoomStart = dpg.get_plot_mouse_pos()
            print(f"zoom_drag_handler {display.ZoomStart=}")
    
    def WhichDisplay(self):
        """Find out which display cursor is in"""
        if self.FileDialog.Shown(): return None
        mousePos = dpg.get_mouse_pos()
        plotPos1 = dpg.get_item_pos(self.SpecDisplay1.specPlot)
        plotRect1 = dpg.get_item_rect_size(self.SpecDisplay1.specPlot)
        plotPos2 = dpg.get_item_pos(self.SpecDisplay2.specPlot)
        plotRect2 = dpg.get_item_rect_size(self.SpecDisplay2.specPlot)
        plotPos3 = dpg.get_item_pos(self.SpecDisplay3.specPlot)
        plotRect3 = dpg.get_item_rect_size(self.SpecDisplay3.specPlot)
        display = None
        if mousePos[1] > plotPos1[1] and mousePos[1] < plotPos1[1] + plotRect1[1] and mousePos[0] > plotPos1[0]: # click on spectrogram1
            display = self.SpecDisplay1
        elif mousePos[1] > plotPos2[1] and mousePos[1] < plotPos2[1] + plotRect2[1] and mousePos[0] > plotPos2[0]: # click on spectrogram2
            display = self.SpecDisplay2
        elif mousePos[1] > plotPos3[1] and mousePos[1] < plotPos3[1] + plotRect3[1] and mousePos[0] > plotPos3[0]: # click on spectrogram3
            display = self.SpecDisplay3
        return display
        
    def zoom_release_handler(self, sender, app_data, user_data):
        """Implement zoom for power and amplitude auxiliary displays"""
        display = self.WhichDisplay()
        if display is not None and display.ZoomStart is not None:
            plotPos = dpg.get_plot_mouse_pos()
            if plotPos != display.ZoomStart:
                print(f"zoom_release_handler drag on plot {display.ZoomStart=} {plotPos=}")              
                xLim = dpg.get_axis_limits(display.specXaxis)
                yLim = dpg.get_axis_limits(display.specYaxis)
                a = int(yLim[0] / display.maxF * (display.freqBins-1)); b = int(yLim[1] / display.maxF * (display.freqBins-1))
                peak = (numpy.argmax(display.npPsd[a:b]) + a) / (display.freqBins-1) * display.maxF
                dpg.set_axis_limits(display.psdYaxis, yLim[0], yLim[1])
                dpg.set_axis_limits(display.ampXaxis, xLim[0], xLim[1])               
                dpg.set_item_label(display.psdXaxis, f"Peak {peak:.1f} kHz")
                minPsd =  display.npPsd[a:b].min(); maxPsd = display.npPsd[a:b].max()
                dpg.set_axis_limits(display.psdXaxis, minPsd, maxPsd)
                self.lastMousePlotPos = self.lastMousePos = None
                dpg.configure_item(display.specXaxis, label=f"Time seconds")
                a = int(display.sample_rate * (xLim[0] - display.minT))
                b = int(display.sample_rate * (xLim[1] - display.minT))
                display.ZoomRecording = display.Recording[a:b]
                print(f"zoom_release_handler on plot {xLim=} {yLim=} {display.minT=} {a=} {b=} {display.Recording.shape=} {display.ZoomRecording.shape=}") 
                display.zoomed = True
            display.ZoomStart = None
        elif display is not None:
            mousePos = dpg.get_mouse_pos()
            mousePlotPos = dpg.get_plot_mouse_pos()             
            print(f"click on spectrogram {mousePlotPos=} {display.minT=}")
            if dpg.is_key_down(dpg.mvKey_Prior): 
                self.SpecDisplay1.minF = self.SpecDisplay2.minF = self.SpecDisplay3.minF = mousePlotPos[1]
                self.SpecDisplay1.DisplaySpectogram()                
                if dpg.is_item_shown(self.SpecDisplay2.topGroup): self.SpecDisplay2.DisplaySpectogram()
                if dpg.is_item_shown(self.SpecDisplay3.topGroup): self.SpecDisplay3.DisplaySpectogram()
            elif dpg.is_key_down(dpg.mvKey_Next): 
                self.SpecDisplay1.maxF = self.SpecDisplay2.maxF = self.SpecDisplay3.maxF = mousePlotPos[1]
                self.SpecDisplay1.DisplaySpectogram()   
                if dpg.is_item_shown(self.SpecDisplay2.topGroup): self.SpecDisplay2.DisplaySpectogram()
                if dpg.is_item_shown(self.SpecDisplay3.topGroup): self.SpecDisplay3.DisplaySpectogram()
            elif self.lastMousePlotPos is not None:
                print(f"second click {self.lastMousePlotPos=} {mousePlotPos=}")
                xLim = dpg.get_axis_limits(display.specXaxis)
                yLim = dpg.get_axis_limits(display.specYaxis)
                print(f"zoom_release_handler not zoom {mousePos=} {xLim=}, {yLim=} == [{display.minT, display.maxT}], [{display.minF,display.maxF}]")
                if display.zoomed and math.isclose(xLim[0],display.minT,abs_tol=0.001) and math.isclose(xLim[1],display.maxT,abs_tol=0.001) and math.isclose(yLim[0],display.minF,abs_tol=1.0) and math.isclose(yLim[1],display.maxF,abs_tol=1.0):
                    # needed to handle unzoom
                    print(f"zoom_release_handler unzoom {mousePos=} {xLim=} {yLim=}")
                    dpg.set_axis_limits(display.psdYaxis, yLim[0], yLim[1])
                    dpg.set_axis_limits(display.ampXaxis, xLim[0], xLim[1])           
                    peak = numpy.argmax(display.npPsd) / (display.freqBins-1) * display.maxF
                    dpg.set_item_label(display.psdXaxis, f"Peak {peak:.1f} kHz")
                    minPsd =  display.npPsd.min(); maxPsd = display.npPsd.max()
                    dpg.set_axis_limits(display.psdXaxis, minPsd, maxPsd)
                    self.lastMousePlotPos = self.lastMousePos = None
                    dpg.configure_item(display.specXaxis, label=f"Time seconds")
                    display.zoomed = False; display.ZoomRecording = None
                else:
                    #display interval between clicks
                    plotInterval = abs(self.lastMousePlotPos[0] - mousePlotPos[0])
                    if plotInterval > 0.002:
                        tMin = min(self.lastMousePlotPos[0], mousePlotPos[0]) # time
                        l = f"{plotInterval*1000:.0f} ms"
                        offset = abs(mousePos[0] - self.lastMousePos[0]) # pixels
                        f = min(mousePlotPos[1], self.lastMousePlotPos[1]) - 15
                        dpg.add_plot_annotation(parent=display.specPlot, label=l, default_value=(tMin, f), offset=(offset, 1), color=[80, 0, 80, 256]) 
                        print(f"zoom_release_handler {plotInterval=} {tMin=} {offset=} on plot")
                    self.lastMousePlotPos = self.lastMousePos = None
            else: 
                self.lastMousePlotPos = mousePlotPos
                self.lastMousePos = mousePos

    def label_drag_handler(self, sender, app_data, user_data):
        """Record start of call selection"""
        if self.LabelStartPlot is None:
            self.LabelDragDisplay = self.WhichDisplay()
            if self.LabelDragDisplay is not None:
                self.LabelStartPlot = dpg.get_plot_mouse_pos()
                self.LabelStartMouse = dpg.get_mouse_pos()
                if self.EditMode == "None":
                    self.DragStart_MaxT = self.ActiveDisplay.maxT
                    self.DragStart_MinT = self.ActiveDisplay.minT
                    self.dragLastUpdate = time.time()
                print(f"label_drag_handler {self.LabelStartPlot=}")
        else:
            if self.EditMode == "None":
                # Drag scroll display
                xChange = self.LabelStartPlot[0] - dpg.get_plot_mouse_pos()[0]
                if time.time() - self.dragLastUpdate > 0.2: # reduce updates
                    if self.DragStart_MinT + xChange < 0: self.ActiveDisplay.maxT = self.Range; self.ActiveDisplay.minT = 0                
                    if self.DragStart_MaxT + xChange > self.ActiveDisplay.duration: 
                        self.ActiveDisplay.maxT = self.ActiveDisplay.duration
                        self.ActiveDisplay.minT = self.ActiveDisplay.maxT - self.Range
                    else: self.ActiveDisplay.maxT = self.DragStart_MaxT + xChange; self.ActiveDisplay.minT = self.DragStart_MinT + xChange                    
                    self.ActiveDisplay.DisplaySpectogram()
                    print(f"label_drag_handler {self.ActiveDisplay.minT=}")
                    dpg.set_value(self.ActiveDisplay.ScrollBar, self.ActiveDisplay.minT) 
                    self.dragLastUpdate = time.time()
            else:
                # Update rectangle for editing
                self.LabelDragDisplay.RectOnSpec(self.LabelStartPlot, dpg.get_plot_mouse_pos())

    def label_release_handler(self, sender, app_data, user_data):
        """Implement call selection editing"""
        if self.EditMode == "None": 
            # finished drag scrolling
            self.LabelStartPlot = None
            return
        display = self.WhichDisplay()
        if self.LabelStartPlot is not None and display is not None:
            plotPos = dpg.get_plot_mouse_pos()
            if plotPos != self.LabelStartPlot:
                if self.AssignSpeciesID is None or self.AssignCallTypeID is None:
                    self.Status("MISSING AN ASSIGN SPECIES VALUE", error=True)
                    return
                self.Status("")
                print(f"label_release_handler on plot {self.LabelStartPlot=} {plotPos=}")
                labelMinT = min(self.LabelStartPlot[0], plotPos[0])#sec
                labelMinF = min(self.LabelStartPlot[1], plotPos[1])#kHz
                labelMaxT = max(self.LabelStartPlot[0], plotPos[0])#sec
                labelMaxF = max(self.LabelStartPlot[1], plotPos[1])#kHz
                
                if self.EditMode == "Source" or self.EditMode == "Train":
                    # edit original file annotations
                    print("label_release_handler Source")
                    if self.AssignSpeciesID == -1:
                        display.calls.Delete(labelMinT, labelMaxT, labelMinF, labelMaxF)
                    else: display.calls.Insert(self.AssignSpeciesID, self.AssignCallTypeID, labelMinT, labelMaxT, labelMinF, labelMaxF)
                    callsCsvPath = os.path.join(display.dir, "ann", f"{display.file}.csv")
                    summary = display.calls.toCSV(callsCsvPath)
                    # alter SpecDisplay species line  
                    if self.MultiFile and self.lastRow is not None and len(config["echoMeterDir"]) == 0:
                        if summary == "":
                            self.FilesDF = self.FilesDF.filter(polars.arange(0, self.FilesDF.height) != self.FileTableRow)  
                        else: 
                            self.FilesDF[self.FileTableRow, 'Bat Call'] = summary
                        dirResults_file = os.path.join(self.SpecDisplay1.dir, "BatDetect2 Results.csv")
                        self.FilesDF.write_csv(dirResults_file) 
                        self.LoadBatDetectTable(self.FileTable, dir=self.ActiveDisplay.dir, loadBatDetect2=False, reset=False)                            
                    display.UpdateAnnotations()
                    display.DisplaySpectogram(UpdateMin= False, sound = False)
                self.LabelStartPlot = None   

    def Status(self, txt, error=False, theme=None):
        """Alters the status line at the bottom of the window"""
        if error:
            if self.StatusLabel is not None:
                dpg.bind_item_theme(self.StatusLabel, self.red_align_right)
                dpg.set_item_label(self.StatusLabel, txt)
            chime.error()
        else:
            if theme == None: dpg.bind_item_theme(self.StatusLabel, self.align_right)
            else: dpg.bind_item_theme(self.StatusLabel, theme)
            dpg.set_item_label(self.StatusLabel, txt)

    def FileDrop(self, data, keys):
        """Implement file or directory drop for Windows platform"""
        print(f"FileDrop {data=}, {keys=}")
        displayN = 1
        if len(keys) > 0: 
            # key held down while dragging load in compare display
            print(f"FileDrop self.SpecDisplay2")
            displayN = 2;
            self.SetActiveDisplayN(2)
        elif self.ActiveDisplay == self.SpecDisplay2: displayN = 2;
        filePath = data[0]
        if filePath.endswith(".pth.tar"):
            print(f"FileDrop new model {filePath}")
            self.refreshAnn = True
            self.classify = Classifier(filePath)
            if self.MultiFile: self.ClassifyDir(self.ActiveDisplay.dir)
            else: self.LoadClassifiedFile(os.path.join(self.ActiveDisplay.dir, self.ActiveDisplay.file), self.ActiveDisplay)
            self.refreshAnn = False
            self.Status(f"Classified with Model {os.path.basename(filePath)}")
        else:
            self.LoadFileOrDir(filePath, displayN)
    
    def SetActiveDisplayN(self, displayN):
        """Make the display N active for arrow keys of file drops"""
        if displayN == 1:
            # main display
            self.ActiveDisplay = self.SpecDisplay1
            self.SpecDisplay1.ShowActiveDisplay(True)
            self.SpecDisplay2.ShowActiveDisplay(False)
            self.SpecDisplay3.ShowActiveDisplay(False)
        elif displayN == 2:
            # compare display
            self.ActiveDisplay = self.SpecDisplay2
            self.SpecDisplay2.ShowActiveDisplay(True)
            self.SpecDisplay1.ShowActiveDisplay(False)
            self.SpecDisplay3.ShowActiveDisplay(False)
        else:
            # compare display
            self.ActiveDisplay = self.SpecDisplay3
            self.SpecDisplay3.ShowActiveDisplay(True)
            self.SpecDisplay2.ShowActiveDisplay(False)
            self.SpecDisplay1.ShowActiveDisplay(False)
            
    def activeButton3(self):
        """Make the compare display (2) active for arrow keys of file drops"""
        self.SetActiveDisplayN(3)
    
    def activeButton2(self):
        """Make the compare display (2) active for arrow keys of file drops"""
        self.SetActiveDisplayN(2)
        
    def activeButton1(self):
        """Make the main display (1) active for arrow keys of file drops"""
        self.SetActiveDisplayN(1)
            
    def LoadFileOrDir(self, f, displayN, nRow=None, dirList=None):
        """Load a file or directory classifying if needed"""
        if displayN > 1:
            print(f"LoadFileOrDir Use Ref SpecDisplay 2")
            if os.path.isdir(f):
                self.Status("Single files only on second display", error=True)
                return
            # no space for file table need to keep track of position in directory
            self.MultiFile = False
            self.SpecDisplay1.RememberDirectory(self.SpecDisplay1.dir, os.path.join(self.SpecDisplay1.dir, self.SpecDisplay1.file))
            if displayN == 2:
                display = self.SpecDisplay2
                dpg.configure_item(self.SpecDisplay2.topGroup, show=True)
            else:
                display = self.SpecDisplay3
                # not space for file table need to keep track of position in directory
                dpg.configure_item(self.SpecDisplay3.topGroup, show=True)
        else:
            print(f"LoadFileOrDir Use normal Window")
            display= self.SpecDisplay1
        dpg.set_value(display.ClassifyLabel, "")
        self.FilesDF = None
        if os.path.isdir(f):
            dirResults_file = os.path.join(f, "BatDetect2 Results.csv")
            display.dir = f
            if display == self.SpecDisplay2 or display == self.SpecDisplay3:
                self.Status("Single files only on second display", error=True)
                return
            self.MultiFile = True;
            dpg.configure_item(self.SpecDisplay2.topGroup, show=False)
            dpg.configure_item(self.SpecDisplay3.topGroup, show=False)
            if os.path.basename(f).startswith("Session_"):
                print(f"LoadFileOrDir single echometer directory {f} found")
                self.Status(f"Classifying single echo meter session at {f}", theme=self.yellow_align_right)
                self.LoadEchoMeterDir(f)
                config['echoMeterDir'] = f
            elif os.path.isfile(dirResults_file) and not self.refreshAnn:
                self.LoadBatDetectTable(self.FileTable, f)
                if self.FilesDF.height > 0:
                    user_data = [self.FileTable,  self.FilesDF, 0, 0]
                    self.TableRow_selected(0, [], user_data)
                    self.ScrollToRow(0)
                config["echoMeterDir"] = ""
                self.Status(f"{f} files already Classified")
            elif any(x.startswith("Session_") for x in os.listdir(f)):
                print(f"LoadFileOrDir multiple echometer subdirectories {f} found")
                self.Status(f"Classifying multiple Echo Meter sessions at {f}")
                self.LoadEchoMeterDir(f)
                config['echoMeterDir'] = f
            elif self.LoadBtoPipelineResults(f):
                self.Status(f"'{f}' BTO Pipeline results loaded", theme=self.green_align_right)
                return
            else:
                self.ClassifyDir(f)
                self.Status(f"Classified directory {f}", theme=self.green_align_right)
            self.resize_handler(0, None, None)
            if self.FilesDF.height > 0:
                user_data = [self.FileTable,  self.FilesDF, 0, 0]
                self.TableRow_selected(0, [], user_data)
                self.ScrollToRow(0)
        elif os.path.isfile(f):
            if display == self.SpecDisplay1: self.MultiFile = False; 
            self.LoadClassifiedFile(f, display, nRow=nRow, dirList=dirList)
            dpg.configure_item(self.saveMapButton, show=False)  
            config["echoMeterDir"] = ""
            self.resize_handler(0, None, None)
        else: self.Status("NO FILE OR DIRECTOY", error=True)
 
    def LoadBtoPipelineResults(self, f):
        """Loads BTO pipeline results instead of BatDetect2 file summary"""
        match = None
        #look for pattern of BTO results - this pattern may change inf future
        for filename in os.listdir(f):
            match = re.match(r".*-results_\d+\.csv$", filename)
            if match: break
        if match:
            print(f"LoadFileOrDir {match=}")
            df = polars.read_csv(os.path.join(f, str(match.group(0))))
            df = df.select([polars.col('ORIGINAL FILE NAME').alias("Filename"),'SCIENTIFIC NAME','CALL TYPE','PROBABILITY'])
            df = df.filter((polars.col("SCIENTIFIC NAME") != "") & (polars.col("CALL TYPE") != "null"))
            agg_df = df.group_by('Filename','SCIENTIFIC NAME','CALL TYPE').agg([polars.col('PROBABILITY').max().alias("maxProb"), polars.col('PROBABILITY').min().alias("minProb"), polars.len().alias("count")]).sort('Filename','maxProb')
            filename = ""
            fileSummary = ""
            latinToLangDict = self.SpeciesNames.set_index('Latin')[self.SpeciesLanguage].to_dict()
            self.FilesDF = polars.DataFrame(schema=[("Filename", polars.Utf8), ("Bat Call", polars.Utf8)]) # Utf8 = string
            for row in agg_df.iter_rows():
                callType = ""
                if filename != row[0]:
                    if len(fileSummary) > 0:
                        new_row = polars.DataFrame({"Filename": [filename], "Bat Call": [fileSummary]})
                        self.FilesDF = self.FilesDF.extend(new_row)
                    fileSummary = ""
                    filename = row[0]
                species = latinToLangDict[row[1]]
                if row[2] != "echolocation": callType = " " + row[2]
                if row[5] > 1: fileSummary += f"{species}{callType} {row[5]} {row[3]:.0%}-{row[4]:.0%}, "
                else: fileSummary += f"{species}{callType} {row[3]:.0%}, "
            if len(fileSummary) > 0:
                new_row = polars.DataFrame({"Filename": [filename], "Bat Call": [fileSummary]})
                self.FilesDF = self.FilesDF.extend(new_row)
            self.LoadBatDetectTable(self.FileTable, f, loadBatDetect2=False)
            user_data = [self.FileTable,  self.FilesDF, 0, 0]
            self.TableRow_selected(0, [], user_data)
            self.ScrollToRow(0)
            config["echoMeterDir"] = ""
            return True
        else: 
            return False
                    
    def LoadEchoMeterDir(self, f):
        self.echoMeter = EchoMeter(self)
        self.LoadGpsTable(self.FileTable, f)                
        dpg.configure_item(self.AssignSpeciesCombo, show=True)
        dpg.configure_item(self.saveMapButton, show=True)   
        self.echoMeterDir = f
        self.Status("All Echo Meter files Classified, select file", theme=self.green_align_right)                 
    
    def SaveMap_click(self):
        """Saves the HTML map of recording locations with links to time expanded files"""
        resultFile = self.echoMeter.SaveMap(GpsFilesDF=self.FilesDF)
        self.Status(f"Map saved as {resultFile}", theme=self.green_align_right)             
            
    def AssignSpeciesCombo_changed(self, sender, app_data, user_data):
        """Allows the call species to be altered or added"""
        species = app_data; 
        if species == "DELETE": self.AssignSpeciesID = -1
        else: self.AssignSpeciesID = self.SpeciesNames[self.SpeciesNames[self.FullSpeciesLanguage] == species].index.values[0]
        #used in numpy array 
        print(f"AssignSpeciesCombo_changed {self.AssignSpeciesID=} {self.FileTableRow=} {len(config['echoMeterDir'])=}")
        
        if self.FileTableRow is not None and len(config["echoMeterDir"]) > 0:
            row = self.FileTableRow
            self.FilesDF[row, "Species"] = species # immutable???
            dpg.configure_item(self.GpsSpeciesCells[row], label=species)
            self.echoMeter.SaveEchoMeterDir(self.FilesDF)
    
    def TruncateFileEnd_click(self):
        self.SpecDisplay1.TruncateFile(self.SpecDisplay1.maxT)
        callsCsvPath = os.path.join(self.SpecDisplay1.dir, "ann", f"{self.SpecDisplay1.file}.csv")
        self.SpecDisplay1.calls.toCSV(callsCsvPath)
        
    def DeleteFile_click(self):
        self.SpecDisplay1.DeleteFile()
        callsCsvPath = os.path.join(self.SpecDisplay1.dir, "ann", f"{self.SpecDisplay1.file}.csv")
        if os.path.exists(callsCsvPath): os.remove(callsCsvPath)
        callsJsonPath = os.path.join(self.SpecDisplay1.dir, "ann", f"{self.SpecDisplay1.file}.json")
        if os.path.exists(callsJsonPath): os.remove(callsJsonPath)
        if self.MultiFile:
            self.FilesDF = self.FilesDF.filter(polars.arange(0, self.FilesDF.height) != self.FileTableRow)
            dirResults_file = os.path.join(self.ActiveDisplay.dir, "BatDetect2 Results.csv")
            self.FilesDF.write_csv(dirResults_file)            
            self.LoadBatDetectTable(self.FileTable, dir=self.ActiveDisplay.dir, loadBatDetect2=False, reset=False)
            if self.lastRow >= self.FilesDF.height:
                self.lastRow = self.FilesDF.height -1
            user_data = [self.FileTable,  self.FilesDF, self.lastRow, self.lastRow]
            self.TableRow_selected(0, [], user_data)
            self.ScrollToRow(self.lastRow)
        else:
            del self.ActiveDisplay.dirFiles[self.ActiveDisplay.dirIndex]
            self.DownKey_pressed(self.DeleteFile, 0, 0)
    
    def AssignCallTypeCombo_changed(self, sender, app_data, user_data):
        """So the call type can be altered from the default echolocation the only one BatDetect2 knows"""
        callType = app_data
        self.AssignCallTypeID = self.CallTypes.index(callType) #used in numpy array
        print(f"AssignCallTypeCombo {callType=} {self.AssignCallTypeID=}")        
                
    def LoadClassifiedFile(self, f, display, nRow=None, dirList=None, minT=None):
        """Claissify a single if it is not already classified using BatDetect2"""
        print(f"LoadClassifiedFile {f=} {minT=}") 
        dir = os.path.dirname(f); file = os.path.basename(f)
        callsCsvPath = os.path.join(dir,"ann", file+".csv")
        if not os.path.isfile(callsCsvPath) or self.refreshAnn:
            print(f"LoadClassifiedFile {callsCsvPath=} not found")
            self.Status(f"Classifying file {f}", theme=self.yellow_align_right)
            results = self.classify.File(f, speciesLanguage=self.SpeciesLanguage)
            if len(results) > 0:
                self.Status(f"Classified file {f}", theme=self.green_align_right)
        display.LoadClassifiedFile(f, rememberDir=not self.MultiFile, nRow=nRow, dirList=dirList, minT=minT)                     
                
    def ClassifyDir(self, dir_path):
        """Claissify whole directory using BatDetect2"""
        with wakepy.keep.running(): # stop PC sleeping
            config["dir"] = dir_path
            files = utils.ListAudioFiles(dir_path, TimeExpanded=False)
            # process files
            dpg.delete_item(self.FileTable, children_only=True, slot=0) # remove columns
            dpg.delete_item(self.FileTable, children_only=True, slot=1) # remove rows
            self.FilesDF = polars.DataFrame(schema=[("Filename", polars.Utf8), ("Bat Call", polars.Utf8)]) # Utf8 = string
            for column in self.FilesDF.columns: 
                dpg.add_table_column(label=column, parent=self.FileTable)
            r = 0;
            self.Status(f"Classifying '{os.path.basename(dir_path)}'", theme=self.yellow_align_right) 
            for index, audio_file in enumerate(files): 
                result = self.classify.File(audio_file, speciesLanguage=self.SpeciesLanguage)
                if len(result) > 0: 
                    self.AddToFileTable(audio_file, result, r)
                    r += 1
                self.Status(f"file {index +1} of {len(files)} Classified", theme=self.yellow_align_right) 
            dirResults_file = os.path.join(dir_path, "BatDetect2 Results.csv")
            self.FilesDF.write_csv(dirResults_file)
            self.FileMinTs = [0.0] * len(self.FilesDF)
            self.Status(f"'{os.path.basename(dir_path)}' files all Classified, select file", theme=self.green_align_right) 
            self.lastRow = None
            config["file"] = ""
                
    def EditModeListbox_changed(self, sender, app_data, user_data):
        print(f"EditModeListbox_changed {sender=} {app_data=} {user_data=}")
        if len(config['echoMeterDir']) > 0: showAssign = True
        else:
            self.EditMode = app_data
            if self.EditMode == "None": showAssign = False
            else: showAssign = True
        dpg.configure_item(self.AssignSpeciesCombo, show=showAssign)
        dpg.configure_item(self.AssignCallTypeCombo, show=showAssign)
        dpg.configure_item(self.TruncateFileEnd, show=showAssign)
        dpg.configure_item(self.DeleteFile, show=showAssign)
        if self.EditMode == "Train":      
            dpg.bind_item_theme(self.SpecDisplay1.SaveSoundbutton, self.magentaButton_theme)
        else:
            dpg.bind_item_theme(self.SpecDisplay1.SaveSoundbutton, self.SpecDisplay1.lBlueButton_theme)


    def SpeciesLanguageCombo_changed(self, sender, app_data, user_data):
        """Alters language of species call annotation and combo boxes"""
        print(f"SpeciesLanguageCombo_changed {sender=} {app_data=} {user_data=}")
        wasNone = False
        if self.SpeciesLanguage is None: wasNone = True
        if app_data == "None":
            app_data = None
        self.SpeciesLanguage = self.SpecDisplay1.SpeciesLanguage = self.SpecDisplay1.calls.SpeciesLanguage = app_data
        self.SpecDisplay2.calls.SpeciesLanguage = self.SpecDisplay2.SpeciesLanguage = app_data
        self.SpecDisplay3.SpeciesLanguage = self.SpecDisplay3.calls.SpeciesLanguage = app_data
        self.AbbrevSpeciesLanguage = self.FullSpeciesLanguage = self.SpeciesLanguage
        if self.SpeciesLanguage == "LatinAbbrev": self.FullSpeciesLanguage = "Latin"
        elif self.SpeciesLanguage == "EnglishAbbrev": self.FullSpeciesLanguage = "English"
        elif self.SpeciesLanguage == "Latin": self.AbbrevSpeciesLanguage = "LatinAbbrev"
        elif self.SpeciesLanguage == "English": self.AbbrevSpeciesLanguage = "EnglishAbbrev"
        if self.SpeciesLanguage is not None:
            sortedSpecies = list(self.SpeciesNames.sort_values(by=["bat",self.FullSpeciesLanguage], ascending=[False,True])[self.FullSpeciesLanguage])
            sortedSpecies.insert(0, "DELETE")
            if wasNone:
                if self.SpecDisplay1.file is not None:                  
                    self.SpecDisplay1.SetClassifyLabel(self.SpecDisplay1.calls.fromCSV(os.path.join(self.SpecDisplay1.dir, "ann", self.SpecDisplay1.file + ".csv")))
                if self.SpecDisplay2.file is not None: 
                    self.SpecDisplay2.SetClassifyLabel(self.SpecDisplay2.calls.fromCSV(os.path.join(self.SpecDisplay2.dir, "ann", self.SpecDisplay2.file + ".csv")))
                if self.SpecDisplay3.file is not None: 
                    self.SpecDisplay3.SetClassifyLabel(self.SpecDisplay3.calls.fromCSV(os.path.join(self.SpecDisplay3.dir, "ann", self.SpecDisplay3.file + ".csv")))
        else: 
            sortedSpecies = []
            dpg.set_value(self.SpecDisplay1.ClassifyLabel, "")
            dpg.set_value(self.SpecDisplay2.ClassifyLabel, "")
            dpg.set_value(self.SpecDisplay3.ClassifyLabel, "")
        dpg.configure_item(self.AssignSpeciesCombo, items=sortedSpecies)
        if sender is not None:
            self.SpecDisplay1.DisplaySpectogram(UpdateMin= False, sound = False)
            self.SpecDisplay2.DisplaySpectogram(UpdateMin= False, sound = False)
            self.SpecDisplay3.DisplaySpectogram(UpdateMin= False, sound = False)
            
    def LowFilterListBox_changed(self, sender, app_data, user_data):
        """Filters low frequencies in sound and spectrogram no longer displays these frequencies"""
        self.SpecDisplay1.minF = self.SpecDisplay2.minF = self.SpecDisplay3.minF = int(app_data.split()[1])
        print(f"LowFilterListBox_changed {sender=} {app_data=} {user_data=} {self.SpecDisplay1.minF=}")
        self.SpecDisplay1.DisplaySpectogram(UpdateMin= False, sound = False)
        self.SpecDisplay2.DisplaySpectogram(UpdateMin= False, sound = False)
        self.SpecDisplay3.DisplaySpectogram(UpdateMin= False, sound = False)
    
    def HighFilterListBox_changed(self, sender, app_data, user_data):
        """Filters high frequencies in sound and spectrogram no longer displays these frequencies"""
        self.SpecDisplay1.maxF = self.SpecDisplay2.maxF = self.SpecDisplay3.maxF = int(app_data.split()[1])
        print(f"FilterListBox_changed {sender=} {app_data=} {user_data=} {self.SpecDisplay1.maxF=}")
        self.SpecDisplay1.DisplaySpectogram(UpdateMin= False, sound = False)
        self.SpecDisplay2.DisplaySpectogram(UpdateMin= False, sound = False)
        self.SpecDisplay3.DisplaySpectogram(UpdateMin= False, sound = False)

    def RangeListbox_changed(self, sender, app_data, user_data):
        """Alters scale of Spectrogram displayed"""
        self.Range = float(app_data.rstrip("s"))
        self.SpecDisplay1.Range_changed(self.Range)
        self.SpecDisplay2.Range_changed(self.Range)
        self.SpecDisplay3.Range_changed(self.Range)
        
    def TableRow_selected(self, sender, app_data, user_data):
        """Displays and plays selected file"""
        table = user_data[0]; df = user_data[1]; dfRow = user_data[2]; gRow = user_data[3]
        print(f"TableRow_selected {dfRow=} {gRow=} {self.lastRow=}")
        self.FileTableRow = dfRow
        if len(config["echoMeterDir"]) > 0 and  not (self.FilesDF[dfRow, "SessionName"] in self.echoMeterDir):
            self.SpecDisplay1.dir = os.path.join(self.echoMeterDir, self.FilesDF[dfRow, "SessionName"])
        try:
            if self.lastRow is not None and gRow != self.lastRow:
                self.FileMinTs[self.lastRow] = self.ActiveDisplay.minT
                dpg.unhighlight_table_row(table, self.lastRow)
        except: print(colorama.Fore.RED + "TableRow_selected dpg bug" + colorama.Fore.RESET)
        dpg.highlight_table_row(table, gRow, color=[0,150,0]) 
        file = df[dfRow, "Filename"] 
        self.lastRow = gRow
        self.LoadClassifiedFile(os.path.join(self.SpecDisplay1.dir,file), self.SpecDisplay1, minT=self.FileMinTs[dfRow])

    def AddToFileTable(self, filename, result, r):
        """Loads file table with clasification summary of each file as it is classified"""
        file = os.path.basename(filename)
        new_row = polars.DataFrame({ "Filename": [file], "Bat Call": [result]})
        self.FilesDF.extend(new_row)
        with dpg.table_row(parent=self.FileTable, height=ROW_PXL * config["scale"]) as tRow:
            dt = utils.FileDate(file)
            if isinstance(dt, datetime.datetime): file = f"{file} ({dt.strftime('%d/%m/%Y %H:%M:%S')})"
            dpg.add_selectable(label=file, callback=self.TableRow_selected, span_columns=True, user_data=[self.FileTable, self.FilesDF, r, r])
            dpg.add_selectable(label=result, callback=self.TableRow_selected, span_columns=True, user_data=[self.FileTable,  self.FilesDF, r, r])
            ysm = dpg.get_y_scroll_max(self.FileTable)
            if ysm > 0: 
                dpg.set_y_scroll(self.FileTable, ysm)
                
    def LoadBatDetectTable(self, table, dir, reset=True, loadBatDetect2=True):
        """Loads file table with classification summary of each file if already classified"""
        print(f"LoadBatDetectTable {table=} {dir=}")
        config["echoMeterDir"] = ""
        df = self.FilesDF
        if reset:
            if loadBatDetect2:
                dirResults_file = os.path.join(self.SpecDisplay1.dir, "BatDetect2 Results.csv")
                self.FilesDF = df = polars.read_csv(dirResults_file)
            self.lastRow = None
            self.FileMinTs = [0.0] * len(self.FilesDF)
        
        nRows, nCols = df.shape
        self.NumFiles = nRows
        dpg.delete_item(table, children_only=True, slot=0) # remove columns
        dpg.delete_item(table, children_only=True, slot=1) # remove rows
        for column in df.columns:
            dpg.add_table_column(label=column, parent=table)
        nRow = nFile = 0
        self.call_cell_ids = []
        for row in df.iter_rows():
            nCol = 0
            for c in range(nCols):
                col_name = df.columns[c]
                a = row[c]
                if col_name == "Filename": 
                    if nCol == 0 and not os.path.exists(os.path.join(dir,a)): 
                        print(colorama.Fore.RED + f"LoadBatDetectTable file does not exist {os.path.join(dir,a)}"  + colorama.Fore.RESET) 
                        nRow -= 1
                        break # ignore file that does not exist
                    tRow = dpg.add_table_row(parent=table, height=ROW_PXL * config["scale"])
                    dt = utils.FileDate(a)
                    if isinstance(dt, datetime.datetime):
                        a = f"{a} ({dt.strftime('%d/%m/%Y %H:%M:%S')})"
                        dpg.add_selectable(label=a, parent=tRow, callback=self.TableRow_selected, span_columns=True, user_data=[table, df, nFile, nRow])
                    else:
                        dpg.add_selectable(label=a, parent=tRow, callback=self.TableRow_selected, span_columns=True, user_data=[table, df, nFile, nRow])
                else:
                    call_cell_id = dpg.add_selectable(label=a, parent=tRow, callback=self.TableRow_selected, span_columns=True, user_data=[table, df, nFile, nRow])
                    self.call_cell_ids.append(call_cell_id)
                nCol += 1
            tRow = None
            nRow += 1
            nFile += 1
        print(f"LoadBatDetectTable {nRow=} {nFile=} {self.FileTableRow=}")
        if not reset:
            #restore selected row
            if self.FileTableRow >= nRow:
                # last row deleted
                self.FileTableRow = nRow -1
            dpg.highlight_table_row(self.FileTable, self.FileTableRow, color=[0,150,0])  

    def LoadGpsTable(self, table, dir_path):
        """Loads file table from EchoMeter GPS based recordings the per file species classification is unreliable"""
        self.echoMeter = EchoMeter(self)
        self.FilesDF = self.echoMeter.LoadEchoMeterDir(dir_path)
        nRows, nCols = self.FilesDF.shape
        self.NumFiles = nRows  
        self.FilesDF.drop('SessionName','Abbrev')
        
        dpg.delete_item(table, children_only=True, slot=0) # remove columns
        dpg.delete_item(table, children_only=True, slot=1) # remove rows
        for column in self.FilesDF.columns: 
            if column == "Class": 
                dpg.add_table_column(label="BatDetect2", width_fixed=True, init_width_or_weight=800, parent=table)
            elif column != "minT":
                dpg.add_table_column(label=column, parent=table)
        self.GpsSpeciesCells = []
        nRow = 0
        for r in range(nRows):
            with dpg.table_row(parent=table, height=ROW_PXL * config["scale"]) as tRow:
                for c in range(nCols):  
                    col_name = self.FilesDF.columns[c]
                    a = self.FilesDF[r, col_name] 
                    if isinstance(a, float) :
                        f = float(a)
                        if math.isnan(f):
                            a = ''
                    if col_name == "Species":
                        speciesCell = dpg.add_selectable(label=str(a), callback=self.TableRow_selected, span_columns=True, user_data=[table, self.FilesDF, r, nRow])
                        self.GpsSpeciesCells.append(speciesCell)
                        dpg.bind_item_theme(speciesCell, self.magentaText_theme)
                    else: 
                        dpg.add_selectable(label=str(a), callback=self.TableRow_selected, span_columns=True, user_data=[table, self.FilesDF, r, nRow])
            nRow += 1
        self.FileMinTs = [0.0] * len(self.FilesDF)
            
    def SaveMap_clicked(self):
        resultFile = self.echoMeter.SaveMap(GpsFilesDF=self.FilesDF)
        self.Status(f"Map saved as {resultFile}", theme=self.green_align_right) 

if __name__ == '__main__':
    import dearpygui.dearpygui as dpg

    dpg.create_context()
    if sys.platform.startswith("win"): DragAndDrop.initialize()
    config = None
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as jsonfile:
                config = json.load(jsonfile)
                print(f"JSON self.config read successful {config=}")
            dpg.create_viewport(title=TITLE, width=config["width"], height=config["height"],
                x_pos=config["x"], y_pos= config["y"], small_icon='Resources/bat_128px.ico', large_icon='Resources/bat_128px.ico')
            config['font'] = config['font'] /config["scale"]
            config['scale'] = 1
        except Exception as e:
            print(colorama.Fore.RED + f"Error reading {CONFIG_FILE} {e}" + colorama.Fore.RESET)
    if config is None:
        # creates default configuration
        other = None
        for s in get_monitors():
            if s.is_primary == False: other = s        
            print(str(s))
        if other is None:
            font = int(s.width / s.width_mm * 1.3)
            scale = s.width / s.width_mm / 4
            print(f"{font=} {scale=}")
            config = {"echoMeterDir": "", "dir": ".", "file": EXAMPLE_FILE, "minT": 0, "maxT": 1.0, 
                "width":  s.width - 200, "height":  int(s.height - (HEADER + STATUS_HT / 2) * scale), "x": 200 , "y":  0, "font": font, "scale": scale,
                "EditMode": "None", "SpeciesLanguage": "EnglishAbbrev", "Range": "1.0", "MultiFile": False}
        else:
            font = int(other.width / other.width_mm* 1.5)
            scale = other.width / other.width_mm / 4
            print(f"{font=} {scale=}")
            config = {"echoMeterDir": "", "dir": ".", "file": EXAMPLE_FILE, "minT": 0, "maxT": 1.0, 
                "width":  other.width, "height":  int(other.height - (HEADER + STATUS_HT / 2) * scale), "x":  other.x, "y":  other.y, "font": font, "scale": scale, 
                "EditMode": "None", "SpeciesLanguage": "EnglishAbbrev", "Range": "1.0", "MultiFile": False}
        dpg.create_viewport(title=TITLE, width=config["width"], height=config["height"],
            x_pos=config["x"], y_pos= config["y"], small_icon='Resources/bat_128px.ico', large_icon='Resources/bat_128px.ico')
                   
    main = MainWindow()
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window(TITLE.replace(" ", ""), True)
    
    # DearPyGui rendering loop
    while dpg.is_dearpygui_running():
        main.SpecDisplay1.UpdateSoundLine(main.SpecDisplay1.specPlot)
        main.SpecDisplay2.UpdateSoundLine(main.SpecDisplay2.specPlot)
        dpg.render_dearpygui_frame()

    with open(CONFIG_FILE, "w") as configfile:
        config["minT"] = float(main.SpecDisplay1.minT); config["maxT" ]= float(main.SpecDisplay1.maxT)
        config["dir"] = main.SpecDisplay1.dir; config["file" ]= main.SpecDisplay1.file
        config['width']=int(config["width"]/config["scale"])
        config['height']=int(config["height"]/config["scale"])
        config['x']=int(config["x"]/config["scale"])
        config['y']= int(config["y"]/config["scale"])
        config['font'] = config['font'] /config["scale"]
        config['scale'] = 1
        config["Range"] = main.SpecDisplay1.Range
        config["EditMode"] = main.EditMode
        config["SpeciesLanguage"] = main.SpecDisplay1.SpeciesLanguage
        config["MultiFile"] = main.MultiFile
        print(f"exit {config=}") 
        json.dump(config, configfile)
    dpg.destroy_context()