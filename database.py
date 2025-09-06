import sqlite3
import json
from datetime import datetime, timedelta
import os

class ConcentrationDB:
    def __init__(self, db_path="concentration_data.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize database tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Sessions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                end_time TIMESTAMP,
                total_duration INTEGER,  -- in seconds
                avg_concentration REAL,
                max_concentration REAL,
                min_concentration REAL,
                total_blinks INTEGER,
                avg_blink_rate REAL,
                distraction_count INTEGER,
                focus_time INTEGER,  -- time spent focused (concentration > 60%)
                distraction_time INTEGER,  -- time spent distracted
                notes TEXT
            )
        ''')
        
        # Session data points table (for detailed tracking)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS session_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                concentration REAL,
                blink_rate REAL,
                distraction_level INTEGER,
                gaze_direction TEXT,
                face_detected BOOLEAN,
                FOREIGN KEY (session_id) REFERENCES sessions (id)
            )
        ''')
        
        # Daily summaries table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS daily_summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date DATE UNIQUE,
                total_sessions INTEGER,
                total_focus_time INTEGER,  -- in seconds
                total_distraction_time INTEGER,
                avg_concentration REAL,
                total_blinks INTEGER,
                productivity_score REAL,  -- calculated score
                notes TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def start_session(self, notes=""):
        """Start a new tracking session"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO sessions (notes) VALUES (?)
        ''', (notes,))
        
        session_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return session_id
    
    def end_session(self, session_id):
        """End a session and calculate summary statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get session data
        cursor.execute('''
            SELECT concentration, blink_rate, distraction_level, timestamp
            FROM session_data 
            WHERE session_id = ? 
            ORDER BY timestamp
        ''', (session_id,))
        
        data_points = cursor.fetchall()
        
        if not data_points:
            conn.close()
            return None
        
        # Calculate statistics
        concentrations = [dp[0] for dp in data_points if dp[0] is not None]
        blink_rates = [dp[1] for dp in data_points if dp[1] is not None]
        distraction_levels = [dp[2] for dp in data_points if dp[2] is not None]
        
        start_time = datetime.fromisoformat(data_points[0][3])
        end_time = datetime.fromisoformat(data_points[-1][3])
        total_duration = int((end_time - start_time).total_seconds())
        
        avg_concentration = sum(concentrations) / len(concentrations) if concentrations else 0
        max_concentration = max(concentrations) if concentrations else 0
        min_concentration = min(concentrations) if concentrations else 0
        
        total_blinks = sum(blink_rates) * (total_duration / 60) if blink_rates else 0  # Approximate
        avg_blink_rate = sum(blink_rates) / len(blink_rates) if blink_rates else 0
        
        distraction_count = sum(1 for d in distraction_levels if d > 10)
        focus_time = sum(1 for c in concentrations if c > 60)  # Count of high concentration points
        distraction_time = sum(1 for c in concentrations if c < 40)  # Count of low concentration points
        
        # Update session record
        cursor.execute('''
            UPDATE sessions SET 
                end_time = ?,
                total_duration = ?,
                avg_concentration = ?,
                max_concentration = ?,
                min_concentration = ?,
                total_blinks = ?,
                avg_blink_rate = ?,
                distraction_count = ?,
                focus_time = ?,
                distraction_time = ?
            WHERE id = ?
        ''', (end_time, total_duration, avg_concentration, max_concentration, 
              min_concentration, total_blinks, avg_blink_rate, distraction_count,
              focus_time, distraction_time, session_id))
        
        conn.commit()
        conn.close()
        
        return {
            'session_id': session_id,
            'total_duration': total_duration,
            'avg_concentration': avg_concentration,
            'max_concentration': max_concentration,
            'min_concentration': min_concentration,
            'total_blinks': total_blinks,
            'avg_blink_rate': avg_blink_rate,
            'distraction_count': distraction_count,
            'focus_time': focus_time,
            'distraction_time': distraction_time
        }
    
    def add_data_point(self, session_id, concentration, blink_rate, distraction_level, gaze_direction, face_detected):
        """Add a data point to the current session"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO session_data 
            (session_id, concentration, blink_rate, distraction_level, gaze_direction, face_detected)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (session_id, concentration, blink_rate, distraction_level, gaze_direction, face_detected))
        
        conn.commit()
        conn.close()
    
    def get_session_history(self, days=7):
        """Get session history for the last N days"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        start_date = datetime.now() - timedelta(days=days)
        
        cursor.execute('''
            SELECT * FROM sessions 
            WHERE start_time >= ? 
            ORDER BY start_time DESC
        ''', (start_date,))
        
        sessions = cursor.fetchall()
        conn.close()
        
        return sessions
    
    def get_daily_summary(self, date):
        """Get daily summary for a specific date"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM daily_summaries 
            WHERE date = ?
        ''', (date,))
        
        summary = cursor.fetchone()
        conn.close()
        
        return summary
    
    def get_weekly_report(self, start_date):
        """Get weekly report data"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        end_date = start_date + timedelta(days=7)
        
        cursor.execute('''
            SELECT 
                DATE(start_time) as date,
                COUNT(*) as sessions,
                AVG(avg_concentration) as avg_concentration,
                SUM(focus_time) as total_focus_time,
                SUM(distraction_time) as total_distraction_time,
                SUM(total_blinks) as total_blinks
            FROM sessions 
            WHERE start_time >= ? AND start_time < ?
            GROUP BY DATE(start_time)
            ORDER BY date
        ''', (start_date, end_date))
        
        report = cursor.fetchall()
        conn.close()
        
        return report
    
    def export_to_csv(self, days=30):
        """Export session data to CSV format"""
        import csv
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        start_date = datetime.now() - timedelta(days=days)
        
        cursor.execute('''
            SELECT 
                s.start_time,
                s.end_time,
                s.total_duration,
                s.avg_concentration,
                s.max_concentration,
                s.min_concentration,
                s.total_blinks,
                s.avg_blink_rate,
                s.distraction_count,
                s.focus_time,
                s.distraction_time,
                s.notes
            FROM sessions s
            WHERE s.start_time >= ?
            ORDER BY s.start_time DESC
        ''', (start_date,))
        
        sessions = cursor.fetchall()
        conn.close()
        
        # Create CSV content
        csv_content = []
        csv_content.append([
            'Start Time', 'End Time', 'Duration (sec)', 'Avg Concentration', 
            'Max Concentration', 'Min Concentration', 'Total Blinks', 
            'Avg Blink Rate', 'Distraction Count', 'Focus Time', 
            'Distraction Time', 'Notes'
        ])
        
        for session in sessions:
            csv_content.append([
                session[0], session[1], session[2], session[3],
                session[4], session[5], session[6], session[7],
                session[8], session[9], session[10], session[11]
            ])
        
        return csv_content
    
    def get_productivity_trends(self, days=30):
        """Get productivity trends over time"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        start_date = datetime.now() - timedelta(days=days)
        
        cursor.execute('''
            SELECT 
                DATE(start_time) as date,
                AVG(avg_concentration) as avg_concentration,
                AVG(focus_time * 1.0 / (focus_time + distraction_time)) as focus_ratio,
                COUNT(*) as session_count
            FROM sessions 
            WHERE start_time >= ? AND focus_time + distraction_time > 0
            GROUP BY DATE(start_time)
            ORDER BY date
        ''', (start_date,))
        
        trends = cursor.fetchall()
        conn.close()
        
        return trends



