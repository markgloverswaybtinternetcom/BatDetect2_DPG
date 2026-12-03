import dearpygui.dearpygui as dpg
import sys, os, time, datetime, psutil, textwrap, soundfile, colorama, WavUtil
from mutagen.mp3 import MP3
if sys.platform.startswith("win"): 
    import win32api

MAX_SECS = 5.0
LastRowSelected = None #fixes bug 

class FileDialog(): 
    """Provides fast sound file selection in DearPyGui with info designed for wav files"""
    def __new__(cls, *args, **kwargs):
        return super().__new__(cls)
        
    def __init__(self, loadCallback):
        self.loadCallback = loadCallback
        dirsTxtFile = os.path.join('Resources', 'BatRecordingDirectories.txt')
        if not os.path.exists(dirsTxtFile):
            f = open(dirsTxtFile, 'w')
            if sys.platform.startswith("win"):             
                f.write(os.path.join(os.path.expanduser("~"), "Downloads"))
                f.write("\n" + os.path.join(os.path.expanduser("~"), "Documents"))
                f.write("\n" + os.path.join(os.path.expanduser("~"), "Desktop"))
            else:
                f.write(os.path.join(os.path.expanduser("~"), "Downloads", "")) # Linux needs separator on end
                f.write("\n" + os.path.join(os.path.expanduser("~"), "Documents", ""))
                f.write("\n" + os.path.join(os.path.expanduser("~"), "Desktop", ""))
            f.close()
        with open(dirsTxtFile, 'r') as file:
            self.RoostDirs = file.read().splitlines()
        drives = self.LoadMediaDrives()
        self.RoostDirs.extend(drives)
        
        self.history = []
        self.SecondDisplayShown = False
        self.displayFileActionButtons = self.displayDirActionButtons = False
        hwidth, hheight, _, hdata = dpg.load_image( "Resources/home.png")
        mfwidth, mfheight, _, mfdata = dpg.load_image("Resources/mini_folder.png")
        with dpg.texture_registry():
            ico_home = dpg.add_static_texture( width=hwidth, height=hheight, default_value=hdata)
            self.img_mini_folder = dpg.add_static_texture( width=mfwidth, height=mfheight, default_value=mfdata)

        with dpg.window(label="File dialog", show=False, modal=True, width=1000, height=-1, no_collapse=True, pos=(0, 100)) as self.window:
            self.CurrentDirectoryText = dpg.add_text("Home")
            with dpg.table(height=525, width=-1, clipper=True, resizable=True, policy=dpg.mvTable_SizingStretchProp, 
                borders_innerV=True, reorderable=True, hideable=True, scrollX=True, scrollY=True, sortable=True, callback=self.sort_callback) as self.table:
                dpg.add_table_column(label=' ', init_width_or_weight=4)
                dpg.add_table_column(label='Name', init_width_or_weight=110)
                dpg.add_table_column(label='Length', init_width_or_weight=15)
                dpg.add_table_column(label='Sample Rate', init_width_or_weight=25)
                dpg.add_table_column(label='Date', init_width_or_weight=30)
            with dpg.group(horizontal=False):
                with dpg.group(horizontal=True):
                    self.RoostDirButton = dpg.add_image_button(ico_home, label="Bat Recording Dirs", callback=self.DisplayRoost)
                    self.RoostAddDirInputText = dpg.add_input_text(hint="Directory full path")
                    self.RoostAddDirButton = dpg.add_button(label="Add Bat Recording Dir", callback=self.AddRoost_callback)
                    self.UpDirButton = dpg.add_button(arrow=True, direction=dpg.mvDir_Up,label="Up Dir", callback=self.UpDir_callback)
                    self.loadFileButton = dpg.add_button(label="Load WAV", show=False, callback=self.LoadFileSelected_callback)
                    self.loadDirButton = dpg.add_button(label="Load all WAVs", show=False, callback=self.LoadDir_callback)
                    self.loadCompareButton = dpg.add_button(label="Load comparison WAV", show=False, callback=self.LoadFileComparison_callback)
                    self.load2ndCompareButton = dpg.add_button(label="Load 2nd comparison WAV", show=False, callback=self.LoadFile2ndComparison_callback)
                    self.SplitLongWavs = dpg.add_button(label="Split Long WAVs", show=False, callback=self.SplitLongWavs_callback)
                    self.TimeCompressWavs = dpg.add_button(label="Time Compress WAVs", show=False, callback=self.TimeCompressWavs_callback)
                    self.WavMetadataButton = dpg.add_button(label="WAV Metadata in Console", show=False, callback=self.WavMetadata_callback)                               
        with dpg.item_handler_registry(tag="file dialog resize handler"):
            dpg.add_item_resize_handler(callback=self.resize_handler)
        dpg.bind_item_handler_registry(self.window, "file dialog resize handler")
        
        # style for the GUI elements
        with dpg.theme() as self.redText_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Text, (200, 0, 0, 255), category=dpg.mvThemeCat_Core)                
        with dpg.theme() as self.greenText_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Text, (0, 150, 0, 255), category=dpg.mvThemeCat_Core) 
        with dpg.theme() as greenButton_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (0, 100, 0, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (0, 125, 0, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (0, 150, 0, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 10, category=dpg.mvThemeCat_Core)
        with dpg.theme() as gbButton_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (0, 100, 100, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (0, 125, 125, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (0, 150, 150, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 10, category=dpg.mvThemeCat_Core)
        with dpg.theme() as navButton_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_Button, (0, 75, 100, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (0, 100, 125, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (0, 125, 150, 255), category=dpg.mvThemeCat_Core)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 10, category=dpg.mvThemeCat_Core)
        with dpg.theme() as self.size_alignt:
            with dpg.theme_component(dpg.mvThemeCat_Core):
                dpg.add_theme_style(dpg.mvStyleVar_SelectableTextAlign, x=1, y=.5) 
        dpg.bind_item_theme(self.loadFileButton, greenButton_theme)
        dpg.bind_item_theme(self.loadDirButton, greenButton_theme)
        dpg.bind_item_theme(self.loadCompareButton, gbButton_theme)
        dpg.bind_item_theme(self.load2ndCompareButton, gbButton_theme)
        dpg.bind_item_theme(self.RoostDirButton, navButton_theme)
        dpg.bind_item_theme(self.RoostAddDirButton, navButton_theme)
        dpg.bind_item_theme(self.UpDirButton, navButton_theme)
        self.sorted = False 
        
    def Show(self):
        global LastRowSelected
        print(f"FileDialog Show {len(self.history)=}")
        if len(self.history) == 0: 
            LastRowSelected = self.selectedDir = self.selectedFile = None;
            self.DisplayRoost()
        dpg.configure_item(self.window, show=True) 
    
    def Shown(self):
        """Allows Mainwindow to check if it should react to clicks = DearPyGui bug"""
        return dpg.is_item_shown(self.window)
    
    def LoadMediaDrives(self):
        all_drives = psutil.disk_partitions()
        if os.name == 'posix':
            drive_list = [drive.mountpoint for drive in all_drives if drive.mountpoint and drive.mountpoint.startswith("/media")]
        else:
            drive_list = [drive.mountpoint for drive in all_drives if drive.mountpoint]
        return drive_list

    def DisplayRoost(self):
        """Displays the top level list (Roost) that should include the bat sound directories"""
        # alter buttons for Roost directory
        dpg.configure_item(self.RoostDirButton, show=False)
        dpg.configure_item(self.RoostAddDirButton, show=True)
        dpg.configure_item(self.RoostAddDirInputText, show=True)
        dpg.configure_item(self.UpDirButton, show=False)
        self.FileActionButtons(False)        
        self.IsRoostDir = True      
        self.DisplayFiles(self.RoostDirs)
        dpg.set_value(self.CurrentDirectoryText, "Home")
        
    def AddRoost_callback(self, sender, app_data, user_data):
        """Add a bat sound directory to the top level list (Roost)"""
        newDir = dpg.get_value(self.RoostAddDirInputText)
        if os.path.isdir(newDir):
            self.RoostDirs.append(newDir)
            f = open(os.path.join('Resources', 'BatRecordingDirectories.txt'), 'a')
            f.write(f"\n{newDir}")
            f.close()
            self.DisplayRoost()
            dpg.set_value(self.RoostAddDirInputText, "")
            if sys.platform.startswith("win"): 
                cwd = os.getcwd()
                # create Classify.bat so easy to drop directories for classification
                f = open(f"{newDir}/Classify.bat", 'w')
                f.write('title Classifying %~nx1%')
                f.write(f'\ncall "{cwd}\\.venv\\Scripts\\activate.bat"')
                f.write(f'\npython "{cwd}\\cli.py" %1')
                f.write("\npause")
                f.close()
        
    def DisplayDir(self, dir):
        #print(f"DisplayDir {dir=}")
        if self.IsRoostDir == True:
            # descending from top so add extra buttons for ordinary directories
            dpg.configure_item(self.RoostDirButton, show=True)
            dpg.configure_item(self.RoostAddDirButton, show=False)
            dpg.configure_item(self.RoostAddDirInputText, show=False)
            dpg.configure_item(self.UpDirButton, show=True)            
            self.IsRoostDir = False
        files = [os.path.join(dir, f) for f in os.listdir(dir) if f != "ann"]
        if dir.endswith('Downloads'):
            files.sort(key=os.path.getctime, reverse=True)
        self.DisplayFiles(files)
        dpg.set_value(self.CurrentDirectoryText, dir)
    
    def DirActionButtons(self, display = True):
        if self.displayDirActionButtons != display:
            dpg.configure_item(self.loadDirButton, show=display)                 
            dpg.configure_item(self.SplitLongWavs, show=display)
            dpg.configure_item(self.TimeCompressWavs, show=display)
            self.displayDirActionButtons = display
            
    def FileActionButtons(self, selected = True):
        if self.displayFileActionButtons != selected:
            dpg.configure_item(self.loadFileButton, show=selected)
            dpg.configure_item(self.loadCompareButton, show=selected)                    
            if self.SecondDisplayShown: dpg.configure_item(self.load2ndCompareButton, show=selected)                    
            dpg.configure_item(self.WavMetadataButton, show=selected)
            self.displayFileActionButtons = selected
            
    def DisplayFiles(self, paths):
        """Displays a list sound files and directories as a selectable table including specialised sound file info"""        
        global LastRowSelected
        dpg.delete_item(self.table, children_only=True, slot=1) # remove rows
        self.sorted = False # now replacing any sorting
        LastRowSelected = None
        nRow = 0
        self.DirActionButtons(False)
        self.FileActionButtons(False)
        for entry in paths:
            #print(f"DisplayFiles {entry=}")            
            if entry[-1] == "/": # linux dirs
                entry = entry[:-1]
            name = os.path.basename(entry);
            if os.path.isdir(entry):
                if name.startswith("$") or name.startswith(".") or name == "System Volume Information":
                    continue
                tRow = dpg.add_table_row(parent=self.table)
                dpg.add_image_button(self.img_mini_folder, parent=tRow, height=12, callback=self.TableRow_selected, user_data=[self.table, nRow, entry]) 
                if entry.endswith("\\"): 
                    vInfo = win32api.GetVolumeInformation(entry)
                    name = entry.replace("\\","") 
                    if vInfo[4] == "exFAT" or vInfo[4] == "FAT32": name += " " + vInfo[0] # exchangable drive
                    dpg.add_selectable(label=name, parent=tRow, callback=self.TableRow_selected, user_data=[self.table, nRow, entry])
                else:
                    if os.path.basename(entry).startswith("Session_"): self.DirActionButtons(True) # echometer session(s)
                    dpg.add_selectable(label=name, parent=tRow, callback=self.TableRow_selected, user_data=[self.table, nRow, entry])
                    dpg.add_selectable(label="", parent=tRow, callback=self.TableRow_selected, user_data=[self.table, nRow, entry])
                    dpg.add_selectable(label="", parent=tRow, callback=self.TableRow_selected, user_data=[self.table, nRow, entry])
                    creation_time = datetime.datetime.fromtimestamp(os.path.getmtime(entry))
                    dpg.add_selectable(label=creation_time.strftime("%d/%m/%Y %H:%M"), parent=tRow, callback=self.TableRow_selected, user_data=[self.table, nRow, entry])
                nRow += 1
            elif os.path.isfile(entry) and (entry.lower().endswith(".wav") or entry.lower().endswith(".mp3")):
                if entry.lower().endswith(".wav"):
                    try:
                        duration, sample_rate = WavUtil.WavDetails(entry)
                    except Exception as e: 
                        print(colorama.Fore.RED + f"Error reading {entry} {e}" + colorama.Fore.RESET)
                        continue
                    self.DirActionButtons(True)
                else:
                    audio = MP3(entry)
                    duration = audio.info.length
                    sample_rate = audio.info.bitrate
                tRow = dpg.add_table_row(parent=self.table)
                dpg.add_selectable(label="", parent=tRow, callback=self.TableRow_selected, user_data=[self.table, nRow, entry])
                file_selectable = dpg.add_selectable(label=name, parent=tRow, callback=self.TableRow_selected, user_data=[self.table, nRow, entry])                                       
                if sample_rate > 0:
                    cell_length = dpg.add_selectable(label=f"{duration:.1f} sec", parent=tRow, callback=self.TableRow_selected, user_data=[self.table, nRow, entry])
                    cell_sr = dpg.add_selectable(label=f"{sample_rate / 1000} kHz", parent=tRow, callback=self.TableRow_selected, user_data=[self.table, nRow, entry])
                    dpg.bind_item_theme(cell_length, self.size_alignt)
                    dpg.bind_item_theme(cell_sr, self.size_alignt)                  
                else:
                    dpg.add_selectable(label="", parent=tRow, callback=self.TableRow_selected, user_data=[self.table, nRow, entry])
                    dpg.add_selectable(label="", parent=tRow, callback=self.TableRow_selected, user_data=[self.table, nRow, entry])
                creation_time = datetime.datetime.fromtimestamp(os.path.getmtime(entry))
                dpg.add_selectable(label=creation_time.strftime("%d/%m/%Y %H:%M"), parent=tRow, callback=self.TableRow_selected, user_data=[self.table, nRow, entry])
                nRow += 1
                
    def FindFileInTable(self, filepath):
        filename = os.path.basename(filepath)
        rows = dpg.get_item_children(self.table, 1)
        nRow = 0
        for row in rows:
            fCell = dpg.get_item_children(row, 1)[1]
            f = dpg.get_item_label(fCell)
            if f == filename: break
            nRow += 1
        else:
            print(colorama.Fore.RED +  f"FindFileInTable {filepath=} NOT FOUND" + colorama.Fore.RESET)            
            return None
        return nRow
                
    def TableRow_selected(self, sender, app_data, user_data):
        """Selecting a table row list a directory or selects a sound file"""
        global LastRowSelected # fixes bug getting old value of self
        table = user_data[0]; nRow = user_data[1]; filepath = user_data[2]
        #print(f"TableRow_selected {nRow=} {filepath=}")
        if LastRowSelected is not None: 
            dpg.unhighlight_table_row(table, LastRowSelected)
        if os.path.isdir(filepath):
            self.history.append(filepath)
            self.DisplayDir(filepath)
        else:
            self.selectedFile = filepath
            self.selectedDir = os.path.dirname(filepath)
            self.FileActionButtons(True)
            if self.sorted:
                # if sorted nRow is wrong, so must find filename
                self.nRow = self.FindFileInTable(filepath)
            dpg.highlight_table_row(table, nRow, color=[0,100,0]) 
            LastRowSelected = self.nRow = nRow 
            # do not add code as will stop selecting rows or buttons
   
    def GetDirList(self):
        dirList = []; dirIndex = -1
        i = 0
        for row in dpg.get_item_children(self.table, 1):
            filenameCell = dpg.get_item_children(row, 1)[1]
            f = os.path.join(self.selectedDir, dpg.get_item_label(filenameCell))
            if f.lower().endswith(".wav"):       
                dirList.append(f)
                if self.selectedFile == f: dirIndex = i
                i += 1
        return dirIndex, dirList
            
    def LoadFileSelected_callback(self):
        """Selected file or directory goes to the main display"""
        if self.loadCallback is not None:
            dpg.configure_item(self.window, show=False)
            if self.selectedFile is not None:
                dirIndex, dirList = self.GetDirList()
                self.loadCallback(self.selectedFile, 1, dirIndex, dirList)
            self.selectedFile = None
    
    def LoadDir_callback(self):
        if self.loadCallback is not None:
            dpg.configure_item(self.window, show=False)
            self.loadCallback(self.history[-1], 1, None, None)
        
    def LoadFileComparison_callback(self):
        """Selected file goes to a second display for comparision"""
        if self.loadCallback is not None:
            dpg.configure_item(self.window, show=False)
            if self.selectedFile is not None:
                dirIndex, dirList = self.GetDirList()
                self.loadCallback(self.selectedFile, 2, dirIndex, dirList)
            self.selectedFile = None
            self.SecondDisplayShown = True
            dpg.configure_item(self.load2ndCompareButton, show=True)
    
    def LoadFile2ndComparison_callback(self):
        """Selected file goes to a third display for comparision"""
        if self.loadCallback is not None:
            dpg.configure_item(self.window, show=False)
            if self.selectedFile is not None:
                dirIndex, dirList = self.GetDirList()
                self.loadCallback(self.selectedFile, 3, dirIndex, dirList)
            self.selectedFile = None
    
    def UpDir_callback(self):
        """Go back to listing the previous directory"""
        if len(self.history) > 0: self.history.pop()
        if len(self.history) == 0: self.DisplayRoost()
        else: self.DisplayDir(self.history[-1])
    
    def WavMetadata_callback(self):
        """WAV file metadata format varies by manufactuer and firmware version, so just do text to console"""
        if self.selectedFile is not None:
            metadata = WavUtil.parse_metadata(self.selectedFile)
            metadata = metadata.splitlines()
            print(f"\n===== {self.selectedFile} == Metadata =====")
            for line in metadata:
                if len(line) > 60:
                    phrases = line.split(',')
                    for phrase in phrases: print(phrase)
                elif len(line) > 0: print(line)
    
    def SplitLongWavs_callback(self):
        """Utility for BTO Pipeline online classifier, which wants short files as it only has file level granularity"""
        for f in os.listdir(self.history[-1]):
            f = os.path.join(self.history[-1], f) 
            if os.path.isfile(f) and (f.lower().endswith(".wav") or f.lower().endswith(".mp3")):
                sf = soundfile.SoundFile(f, 'r')
                sample_rate = sf.samplerate
                duration = sf.frames / sample_rate
                sf.close()
                if duration > MAX_SECS:
                    nSamples = int(MAX_SECS * sample_rate)                    
                    n=0
                    for block in soundfile.blocks(f, blocksize=nSamples):
                        soundfile.write(f"{f.split('.', 1)[0]}_{n}.wav", block, samplerate=sample_rate)
                        n += 1
                    os.remove(f)
                    
    def TimeCompressWavs_callback(self):
        for f in os.listdir(self.history[-1]):
            f = os.path.join(self.history[-1], f)
            if os.path.isfile(f) and (f.lower().endswith(".wav") or f.lower().endswith(".mp3")):
                data, sample_rate = soundfile.read(f)
                soundfile.write(f, data, sample_rate * 10)
        self.DisplayDir(self.history[-1])
    
    def resize_handler(self, sender, app_data, user_data):
        """Handle user resizing the display"""
        windowHeight = dpg.get_item_height(self.window)
        tableHeight = dpg.get_item_height(self.table)
        correctTableHeight = windowHeight - 75
        if abs(tableHeight - correctTableHeight) > 5: 
            #print(f"FileDialog resize_handler {app_data=}")
            dpg.configure_item(self.table, height = correctTableHeight)  
    
    
    def sort_callback(self, sender, sort_specs):
        """Column header selected to sort on column"""
        if sort_specs is None: return # no sorting case
        rows = dpg.get_item_children(sender, 1)
        cols = dpg.get_item_children(sender, 0)
        column_id = sort_specs[0][0]
        i = cols.index(column_id)
        colLabel = dpg.get_item_label(column_id)
        print(f"sort_callback {sort_specs=} {colLabel=}")

        # create a list that can be sorted based on first cell value, keeping track of row and value used to sort
        sortable_list = []
        for row in rows:
            cell = dpg.get_item_children(row, 1)[i]
            label = dpg.get_item_label(cell)
            if len(label) > 0: sortable_list.append([row, label]) # image if directory
        #print(f"sort_callback {sortable_list=}")
        if len(sortable_list) == 0: return

        def _sorter(e):
            return e[1]

        def _uk_date_sorter(e):
            date_obj = datetime.datetime.strptime(e[1], "%d/%m/%Y %H:%M")
            return int(date_obj.strftime("%Y%m%d%H%M"))
            
        if colLabel == "Date":
            sortable_list.sort(key=_uk_date_sorter, reverse=sort_specs[0][1] < 0)
        else:
            sortable_list.sort(key=_sorter, reverse=sort_specs[0][1] < 0)

        # create list of just sorted row ids
        new_order = []
        for pair in sortable_list:
            new_order.append(pair[0])

        dpg.reorder_items(sender, 1, new_order)
        self.sorted = True